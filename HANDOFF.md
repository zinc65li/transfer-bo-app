# Handoff: per-metric transfer-learning BO module

For the agent building the app: `transfer_bo.py` is the core engine,
`test_transfer_bo.py` proves it runs. Build the app (workbook import, UI,
persistence) around `TransferBO.suggest()`. Do not reimplement the modeling.

## Why not Ax's built-in BOTL

Verified on ax-platform 1.3.1: the BOTL adapter crashes (BoTorch tensor
dimension error) when a historical workbook is missing a metric the current
project models (objective or tracked), combined with different
ingredients/parameters. Its model selection also decides use-history
yes/no for all metrics at once. This module does the per-metric version on
native BoTorch primitives (MultiTaskGP, qLogEI, qLogNEHVI) — the same
building blocks Ax BOTL uses internally. Ax itself is not imported; use Ax
only if you want it for experiment bookkeeping.

## How it handles the three gaps

1. **Workbook missing metrics** — one model per metric; a source workbook
   contributes only to metrics it measured (rows with NaN are dropped per
   metric). Metrics with no history use current-project data only. Tracked
   metrics are never modeled unless passed as objective/constraint.
2. **When to use history** — per metric: fit current-only GP and
   current+all-relevant-history multi-task GP, pick by leave-one-out CV
   rank correlation on current-project data. The choice and both CV scores
   come back in `MetricModelInfo` — show them in the UI so the user can see
   why history was or was not used for each metric.
3. **No current-project data** — Sobol space-filling candidates.
4. **Expert priors** — `ExpertPrior(metric, predict)` where predict maps
   raw target-parameter values (n, d) to predicted metric values. It
   enters as a learnable-weight mean function (a >= 0 learned from
   current data; a wrong expert's a collapses to ~0) and competes in the
   same per-metric CV selection against plain and history models.
   `MetricModelInfo` reports the choice, CV scores, and expert weight a.
5. **Location priors (piBO)** — `LocationPrior(center={...}, width=0.25)`
   for "best recipe is probably near X". Native BoTorch
   PriorGuidedAcquisitionFunction, exponent decays with current-project
   row count. Tested with MOO: qLogNEHVI + piBO does not support q>1
   directly (not a sample-reducing acquisition), so the module generates
   sequentially with neutral fantasy rows in that combination.

Conflicting workbooks: each source is a separate task in the multi-task
GP; the model learns each source's correlation with the current project
and down-weights conflicting ones. If the combined history still hurts CV,
selection falls back to current-only for that metric.

Different ingredients: models live in the union parameter space.
Parameters a workbook lacks are filled with a backfill value. For
formulation ingredients, absent means truly 0: list them in
`ingredient_params=[...]` and they backfill to 0 (their bounds must
include 0). Midpoint backfill is only for parameters that existed but
were not recorded. Pass status-quo values via `backfill=` when known. Candidates cover current-project parameters only; source-only
parameters are held fixed at backfill during acquisition optimization.

## Adapting to real workbooks

```python
from transfer_bo import TransferBO, Dataset, Objective, Constraint
import torch

# One Dataset per workbook. X raw values, Y per metric with NaN = not measured.
sources = [Dataset(name="2023_project", param_names=[...], X=..., Y={...}), ...]
bo = TransferBO(
    target_params=[...],                 # current project ingredients
    bounds={p: (lo, hi) for p in ...},   # must cover source-only params too
    sources=sources,
    backfill={...},                      # optional status-quo values
    ingredient_params=[...],             # absent ingredient = 0, not midpoint
)
candidates, infos = bo.suggest(
    target=current_dataset,
    objectives=[Objective("adhesion", maximize=True),
                Objective("viscosity", maximize=False)],
    constraints=[Constraint("ph", bound=8.0, upper=True)],
    q=4,                                  # batch size
)
```

## Assumptions flagged for review (assistant-added defaults)

- Backfill: ingredients listed in `ingredient_params` backfill to 0
  (absent from a recipe means 0, not unknown); other parameters backfill
  to bounds midpoint unless supplied. Midpoint is a modeling choice, not
  data; status-quo values are better when available.
- Model selection needs >= 8 current-project rows for that metric
  (`min_target_for_selection`); below that, history is borrowed without a
  CV check and flagged `mtgp_no_selection` in the info.
- Selection criterion is LOO CV rank correlation, history wins ties.
  Rank correlation measures prediction where already sampled, not
  acquisition quality in unexplored regions.
- Each task standardized separately (different test methods may differ in
  scale/offset). If a source metric is on a reversed scale, flip its sign
  before constructing the Dataset.
- MOO reference point = observed standardized minimum - 0.1 per objective.

## Known limits / not yet handled

- Continuous parameters only. Categorical ingredients need encoding
  (one-hot or BoTorch mixed-space kernels) — not included.
- Pending (suggested but not yet measured) points are not conditioned on;
  generating two batches before measuring the first may duplicate points.
- Exact GP fitting: fine up to ~1000 total rows per metric; beyond that,
  subsample history or switch to approximate GP.
- No parameter constraints (e.g. ingredients summing to 100%) in
  acquisition optimization yet; add via BoTorch `inequality_constraints`
  in `optimize_acqf` if the app needs composition constraints.

## Evidence behind the design (synthetic benchmarks, 2026-12-15)

4 parameters, 60 history points, 8 initial + 16 rounds, 6 seeds.
Helpful history (corr +0.65): multi-task transfer reached near-optimum in
~8 rounds vs ~12 plain. Misleading history (corr -0.34): transfer methods
partially self-protect (mean-function weight -> 0; task correlation goes
negative) but experiments spent in the wrong direction are not recovered;
model selection prevented the one catastrophic seed (3.31 -> 4.24) at the
cost of occasionally rejecting helpful history when CV is noisy.
Expert-prior benchmark (4 seeds, 12 rounds): a fully misleading expert
was rejected by CV in most rounds and finished at 4.51 vs plain 4.34 --
the brakes work. A mostly-helpful but imperfect expert (one parameter's
preference flipped) helped early (round 4: 3.53 vs plain 3.15) but
finished behind plain (4.01 vs 4.34): CV kept selecting it because it
predicts well where already sampled, while its wrong detail misleads
exploration late. Treat expert priors as early-round guidance; consider
decaying expert influence or requiring a growing CV margin in later
rounds if late-stage trapping is a concern.
Benchmark scripts and raw results are in the `benchmark/` folder.

## Requirements

```
pip install torch botorch gpytorch
```
Tested with botorch 0.18.1 / gpytorch 1.15.2 / ax-platform 1.3.1 present
but unused. `python test_transfer_bo.py` must pass before app work starts.

## Intermediate-chain modeling (chain_bo.py)

For the common situation where many intermediate measurements exist
(e.g. emulsion particle size, DMA modulus features) but their link to
final performance (dirt pickup, scratch resistance) is unknown:

    from chain_bo import ChainBO
    bo = ChainBO(target_params, bounds,
                 intermediates=["particle_size", "modulus"])
    cand, info = bo.suggest(target, "scratch", sources=[hist], q=2)

Stage-1 GPs (inputs -> each intermediate) train on every record that
measured that intermediate, including historical records with no final
performance. Stage-2 GP ((intermediates, inputs) -> final) trains on
paired records only; the direct input path is kept. Candidates are
chosen by Monte Carlo expected improvement with uncertainty propagated
through both stages. Relationships do not need to be known in advance.
Preconditions and limits are documented at the top of chain_bo.py --
in particular: paired records are essential, curve measurements must
be reduced to features first, and the synthetic gain (benchmark/
run_chain.py: ~4 rounds to reach direct modeling's 12-round level)
must be validated by backtesting on real historical data before
trusting the magnitude.
