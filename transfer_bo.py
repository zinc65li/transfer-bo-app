"""Per-metric transfer-learning Bayesian optimization on native BoTorch.

Why not Ax's built-in BOTL adapter? In ax-platform 1.3.1 it crashes when a
historical workbook is missing a metric the current project models
(objective or tracked metric), especially combined with different
ingredients/parameters, and its model selection decides use-history yes/no
for all metrics at once. This module implements the per-metric version
directly on BoTorch primitives (MultiTaskGP, LogEI, qLogNEHVI), which are
the same building blocks Ax BOTL uses under the hood:

- One model per metric. A source workbook contributes to a metric only if
  it actually measured that metric. Metrics with no history use
  current-project data only. Tracked metrics are never modeled unless
  listed as objective/constraint, so a missing tracked metric cannot crash
  anything.
- Per metric, "current-only GP" vs "current + all relevant history
  (multi-task GP)" is chosen by leave-one-out CV rank correlation on the
  current-project data. Different metrics can make different choices.
- Different ingredients: models live in the union parameter space.
  Parameters a dataset does not have are filled with a backfill value.
  For formulation ingredients, absent means truly 0 -- list them in
  `ingredient_params` and they backfill to 0 (bounds must include 0).
  Midpoint backfill is only for parameters that existed but were not
  recorded (e.g. an unlogged process temperature); pass status-quo
  values via `backfill=` when known.
  Candidates are generated over current-project parameters only;
  source-only parameters are held fixed at their backfill value.
  ASSUMPTION TO REVIEW: backfill values are a modeling choice, not data.
- Expert priors: an expert prediction function per metric enters as a
  learnable-weight mean function (y = a * expert(x) + b + residual GP,
  a >= 0 learned from current data, so a wrong expert is down-weighted),
  and CV selection chooses among plain / history / expert models.
- Location priors (piBO, BoTorch PriorGuidedAcquisitionFunction): expert
  belief about where the best recipe is, as a Gaussian over parameters,
  weighting acquisition with an exponent that decays as current-project
  data accumulates. Complements expert mean priors (performance shape).
- No current-project data yet: Sobol space-filling candidates.
- Each task (current / each source) is standardized separately, so
  different test methods with different scale/offset do not contaminate
  each other. The multi-task GP learns each source's correlation with the
  current project; conflicting sources are down-weighted automatically.

Requires: torch, botorch, gpytorch (ax-platform optional, not imported).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import torch
from botorch.acquisition import PriorGuidedAcquisitionFunction, qLogExpectedImprovement
from botorch.acquisition.objective import LinearMCObjective
from botorch.acquisition.multi_objective import (
    qLogNoisyExpectedHypervolumeImprovement,
)
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, MultiTaskGP, SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.means import Mean
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.nn import Parameter
import torch.nn.functional as F

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.double)


@dataclass
class Dataset:
    """One project/workbook. X: (n, d) raw parameter values.
    Y: metric name -> (n,) values, NaN where not measured."""

    name: str
    param_names: list[str]
    X: torch.Tensor
    Y: dict[str, torch.Tensor]


@dataclass
class Objective:
    metric: str
    maximize: bool = True


@dataclass
class Constraint:
    metric: str
    bound: float
    # feasible when value <= bound if upper=True else value >= bound
    upper: bool = True


@dataclass
class ExpertPrior:
    """Expert belief about one metric's performance shape.

    predict: callable taking (n, len(target_params)) raw parameter values
    and returning (n,) predicted metric values (any scale/offset; it is
    standardized internally). Must be differentiable w.r.t. its input for
    acquisition optimization (use torch operations).
    """

    metric: str
    predict: object
    name: str = "expert"


class _ExpertMean(Mean):
    """a * standardized_expert(x) + b, a >= 0 learnable."""

    def __init__(self, predict_raw, mu_e, sd_e):
        super().__init__()
        self._predict_raw = predict_raw
        self.register_buffer("mu_e", torch.tensor(float(mu_e)))
        self.register_buffer("sd_e", torch.tensor(float(sd_e)))
        self.raw_a = Parameter(torch.tensor(-0.43))  # softplus -> ~0.5
        self.b = Parameter(torch.tensor(0.0))

    @property
    def a(self):
        return F.softplus(self.raw_a)

    def forward(self, x):
        pred = self._predict_raw(x)
        return self.a * (pred - self.mu_e) / self.sd_e + self.b


@dataclass
class LocationPrior:
    """Expert belief: best recipe is probably near `center` (raw values).

    width: Gaussian sd in normalized [0,1] parameter units (scalar or
    per-parameter dict). exponent0: initial piBO weight; effective
    exponent decays as exponent0 * decay_base ** n_target_rows.
    A uniform mixture floor keeps every region reachable.
    """

    center: dict[str, float]
    width: float | dict[str, float] = 0.25
    exponent0: float = 1.0
    decay_base: float = 0.9
    floor: float = 0.05


class _LocationPriorModule(torch.nn.Module):
    def __init__(self, center_norm, width_norm, floor):
        super().__init__()
        self.register_buffer("center", center_norm)
        self.register_buffer("width", width_norm)
        self.floor = floor

    def forward(self, X):
        # X: batch x q x d (union space, maybe + task column last).
        d = len(self.center)
        z = (X[..., :d] - self.center) / self.width
        log_gauss = -0.5 * (z ** 2).sum(dim=-1)
        # log((1-floor) * exp(log_gauss) + floor), stable enough here
        return torch.logaddexp(
            torch.log(torch.tensor(1.0 - self.floor, dtype=torch.double))
            + log_gauss,
            torch.log(torch.tensor(self.floor, dtype=torch.double)),
        )


@dataclass
class MetricModelInfo:
    metric: str
    choice: str  # 'plain' | 'mtgp' | 'mtgp_no_selection' | 'plain_no_history'
    sources_used: list[str] = field(default_factory=list)
    cv_rank_corr_plain: float | None = None
    cv_rank_corr_mtgp: float | None = None
    cv_rank_corr_expert: float | None = None
    expert_weight_a: float | None = None


def _standardize(y: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    mu, sd = y.mean().item(), y.std().item()
    sd = sd if sd > 1e-12 else 1.0
    return (y - mu) / sd, mu, sd


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    def ranks(v: torch.Tensor) -> torch.Tensor:
        order = v.argsort()
        r = torch.empty_like(order, dtype=torch.double)
        r[order] = torch.arange(len(v), dtype=torch.double)
        return r

    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = ra.norm() * rb.norm()
    return float(ra @ rb / denom) if denom > 0 else 0.0


def _fit(model):
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    model.eval()
    return model


class TransferBO:
    """Suggest candidates for the current project, borrowing per-metric
    strength from historical datasets where CV says it helps."""

    def __init__(
        self,
        target_params: list[str],
        bounds: dict[str, tuple[float, float]],
        sources: list[Dataset] | None = None,
        backfill: dict[str, float] | None = None,
        ingredient_params: list[str] | None = None,
        expert_priors: list[ExpertPrior] | None = None,
        location_prior: LocationPrior | None = None,
        min_target_for_selection: int = 8,
        seed: int = 0,
    ):
        self.target_params = list(target_params)
        self.bounds = bounds
        self.sources = sources or []
        # Union space: target params first, then source-only params.
        extra = []
        for s in self.sources:
            for p in s.param_names:
                if p not in self.target_params and p not in extra:
                    extra.append(p)
        self.all_params = self.target_params + extra
        for p in self.all_params:
            if p not in bounds:
                raise ValueError(f"missing bounds for parameter {p!r}")
        ingredients = set(ingredient_params or [])
        self.backfill = {}
        for p in self.all_params:
            if backfill and p in backfill:
                self.backfill[p] = backfill[p]
            elif p in ingredients:
                if bounds[p][0] > 0.0:
                    raise ValueError(
                        f"ingredient {p!r} bounds {bounds[p]} exclude 0; "
                        "absent ingredient means 0, so bounds must include 0")
                self.backfill[p] = 0.0
            else:
                self.backfill[p] = 0.5 * (bounds[p][0] + bounds[p][1])
        self.expert_priors = {e.metric: e for e in (expert_priors or [])}
        self.location_prior = location_prior
        self.min_target_for_selection = min_target_for_selection
        self.seed = seed

    # ---------- data alignment ----------
    def _align(self, ds: Dataset) -> torch.Tensor:
        """Dataset X -> normalized union-space X in [0, 1]^D."""
        n = len(ds.X)
        out = torch.empty(n, len(self.all_params), dtype=torch.double)
        for j, p in enumerate(self.all_params):
            lo, hi = self.bounds[p]
            if p in ds.param_names:
                col = ds.X[:, ds.param_names.index(p)].double()
            else:
                col = torch.full((n,), float(self.backfill[p]), dtype=torch.double)
            out[:, j] = (col - lo) / (hi - lo)
        return out

    def _metric_rows(self, ds: Dataset, metric: str):
        """(aligned X, y) for rows where this dataset measured `metric`."""
        if metric not in ds.Y:
            return None
        y = ds.Y[metric].double()
        keep = ~torch.isnan(y)
        if keep.sum() < 3:
            return None
        return self._align(ds)[keep], y[keep]

    # ---------- per-metric models ----------
    def _plain_gp(self, X, y_std):
        return _fit(SingleTaskGP(X, y_std.unsqueeze(-1), outcome_transform=None))

    def _mtgp(self, X_t, y_t_std, source_rows):
        blocks_X = [torch.cat([X_t, torch.zeros(len(X_t), 1)], dim=1)]
        blocks_Y = [y_t_std]
        for i, (X_s, y_s_std) in enumerate(source_rows):
            blocks_X.append(
                torch.cat([X_s, torch.full((len(X_s), 1), float(i + 1))], dim=1)
            )
            blocks_Y.append(y_s_std)
        Xall, Yall = torch.cat(blocks_X), torch.cat(blocks_Y).unsqueeze(-1)
        model = _fit(
            MultiTaskGP(Xall, Yall, task_feature=-1, output_tasks=[0],
                        outcome_transform=None)
        )
        return model, Xall, Yall

    def _loo_rank_corr_plain(self, model, X, y_std) -> float:
        with torch.no_grad():
            mean = model.mean_module(X).squeeze(-1)
            K = model.covar_module(X).evaluate()
            K = K + torch.eye(len(X), dtype=torch.double) * model.likelihood.noise.item()
            r = y_std - mean
            Kinv = torch.linalg.inv(K)
            loo = mean + r - (Kinv @ r) / torch.diag(Kinv)
        return _spearman(loo, y_std)

    def _loo_rank_corr_mtgp(self, model, Xall, Yall, n_target, y_t_std) -> float:
        with torch.no_grad():
            tasks = Xall[:, -1].long()
            mean = model.mean_module(Xall)[torch.arange(len(Xall)), tasks]
            K = model.covar_module(Xall).evaluate()
            K = K + torch.diag(model.likelihood.noise.detach()[tasks])
            r = Yall.squeeze(-1) - mean
            Kinv = torch.linalg.inv(K)
            loo = (mean + r - (Kinv @ r) / torch.diag(Kinv))[:n_target]
        return _spearman(loo, y_t_std)

    def build_metric_model(self, metric: str, target: Dataset, sign: float = 1.0):
        """Fit the chosen model for one metric.

        Returns (model, info, y_mean, y_sd, uses_task_feature).
        `sign` = +1 maximize / -1 minimize; applied before standardization
        so acquisition always maximizes.
        """
        rows = self._metric_rows(target, metric)
        if rows is None:
            raise ValueError(f"target dataset has no usable rows for {metric!r}")
        X_t, y_t = rows
        y_signed = sign * y_t
        y_t_std, mu, sd = _standardize(y_signed)

        source_rows, source_names = [], []
        for s in self.sources:
            srows = self._metric_rows(s, metric)
            if srows is None:
                continue  # workbook did not measure this metric: skip it
            X_s, y_s = srows
            source_rows.append((X_s, _standardize(sign * y_s)[0]))
            source_names.append(s.name)

        expert = self.expert_priors.get(metric)

        def expert_gp():
            # Expert predict() takes raw target-parameter values; model
            # inputs are normalized union space, so convert inside.
            def predict_raw(x_norm):
                # Flatten batch dims so expert.predict always sees (n, d).
                shape = x_norm.shape[:-1]
                flat = x_norm.reshape(-1, x_norm.shape[-1])
                cols = []
                for j, p in enumerate(self.target_params):
                    lo, hi = self.bounds[p]
                    cols.append(lo + flat[:, j] * (hi - lo))
                pred = expert.predict(torch.stack(cols, dim=-1))
                return sign * pred.reshape(shape)

            with torch.no_grad():
                pred_t = predict_raw(X_t)
            mu_e, sd_e = pred_t.mean().item(), pred_t.std().item()
            sd_e = sd_e if sd_e > 1e-12 else 1.0
            mean_mod = _ExpertMean(predict_raw, mu_e, sd_e)
            model = _fit(SingleTaskGP(X_t, y_t_std.unsqueeze(-1),
                                      mean_module=mean_mod,
                                      outcome_transform=None))
            return model, float(mean_mod.a.detach())

        if not source_rows and expert is None:
            info = MetricModelInfo(metric, "plain_no_history")
            return self._plain_gp(X_t, y_t_std), info, mu, sd, False

        if len(X_t) < self.min_target_for_selection:
            # Too little current data to judge: borrow, but flag it.
            # History preferred over expert when both exist (data > opinion).
            if source_rows:
                model, _, _ = self._mtgp(X_t, y_t_std, source_rows)
                info = MetricModelInfo(metric, "mtgp_no_selection", source_names)
                return model, info, mu, sd, True
            model, a = expert_gp()
            info = MetricModelInfo(metric, "expert_no_selection",
                                   expert_weight_a=a)
            return model, info, mu, sd, False

        candidates = []  # (cv_score, choice, model, uses_task, expert_a)
        plain = self._plain_gp(X_t, y_t_std)
        s_plain = self._loo_rank_corr_plain(plain, X_t, y_t_std)
        candidates.append((s_plain, "plain", plain, False, None))
        s_mtgp = s_expert = None
        if source_rows:
            mtgp, Xall, Yall = self._mtgp(X_t, y_t_std, source_rows)
            s_mtgp = self._loo_rank_corr_mtgp(mtgp, Xall, Yall, len(X_t), y_t_std)
            candidates.append((s_mtgp, "mtgp", mtgp, True, None))
        if expert is not None:
            emodel, a = expert_gp()
            s_expert = self._loo_rank_corr_plain(emodel, X_t, y_t_std)
            candidates.append((s_expert, "expert", emodel, False, a))

        # Plain wins ties: borrow only when CV says it actually helps.
        # (A wrong expert also self-protects via a -> 0, degenerating to
        # plain; tie-breaking to plain keeps the reported choice honest.)
        candidates.sort(key=lambda c: (c[0], c[1] == "plain"))
        _, choice, model, uses_task, a = candidates[-1]
        info = MetricModelInfo(metric, choice, source_names, s_plain, s_mtgp,
                               s_expert, a)
        return model, info, mu, sd, uses_task

    def _sobol_candidates(self, q: int) -> list[dict[str, float]]:
        from torch.quasirandom import SobolEngine

        unit = SobolEngine(len(self.target_params), scramble=True,
                           seed=self.seed).draw(q).double()
        return [self._denormalize(row) for row in unit]

    def _denormalize(self, unit_row: torch.Tensor) -> dict[str, float]:
        out = {}
        for j, p in enumerate(self.target_params):
            lo, hi = self.bounds[p]
            out[p] = float(lo + unit_row[j].item() * (hi - lo))
        return out

    def suggest(
        self,
        target: Dataset,
        objectives: list[Objective],
        constraints: list[Constraint] | None = None,
        q: int = 1,
    ) -> tuple[list[dict[str, float]], list[MetricModelInfo]]:
        """Next q candidates (target parameters, raw units) + per-metric info."""
        if len(target.X) == 0:
            return self._sobol_candidates(q), []

        if self.location_prior is not None and len(objectives) > 1 and q > 1:
            cands, infos = [], []
            cur = target
            for _ in range(q):
                cand, infos = self.suggest(cur, objectives, constraints, q=1)
                cands.extend(cand)
                # Fantasy row: candidate with current best observed values
                # per metric (neutral placeholder so the next pick differs).
                new_X = torch.cat([cur.X, torch.tensor(
                    [[cand[0][p] for p in self.target_params]],
                    dtype=torch.double)])
                new_Y = {}
                for m, y in cur.Y.items():
                    yy = y[~torch.isnan(y)]
                    fill = yy.median() if len(yy) else torch.tensor(0.0)
                    new_Y[m] = torch.cat([y, fill.reshape(1).double()])
                cur = Dataset(cur.name, cur.param_names, new_X, new_Y)
            return cands, infos

        constraints = constraints or []
        models, infos, mus, sds, task_flags = [], [], [], [], []
        for obj in objectives:
            sign = 1.0 if obj.maximize else -1.0
            model, info, mu, sd, uses_task = self.build_metric_model(
                obj.metric, target, sign=sign)
            models.append(model); infos.append(info)
            mus.append(mu); sds.append(sd); task_flags.append(uses_task)
        for con in constraints:
            model, info, mu, sd, uses_task = self.build_metric_model(
                con.metric, target, sign=1.0)
            models.append(model); infos.append(info)
            mus.append(mu); sds.append(sd); task_flags.append(uses_task)

        # Models that use a task feature need one extra input column.
        # Wrap plain models so every model takes the same input width:
        # append the task column to all, plain GPs ignore it via a fixed
        # zero column trick is NOT valid (it would enter their kernel), so
        # instead require uniform handling: if any model uses the task
        # feature, plain models are refit on union space + task column
        # through MultiTaskGP with a single task. Simpler and safe:
        # see _unify_inputs.
        models = self._unify_inputs(models, task_flags, target, objectives,
                                    constraints)
        any_task = any(task_flags)
        d = len(self.all_params) + (1 if any_task else 0)
        bounds_t = torch.stack([torch.zeros(d), torch.ones(d)])
        fixed = {j: (self.backfill[p] - self.bounds[p][0])
                 / (self.bounds[p][1] - self.bounds[p][0])
                 for j, p in enumerate(self.all_params)
                 if p not in self.target_params}
        if any_task:
            fixed[d - 1] = 0.0  # target task

        model_list = ModelListGP(*models) if len(models) > 1 else models[0]
        X_t = self._align(target)
        if any_task:
            X_base = torch.cat([X_t, torch.zeros(len(X_t), 1)], dim=1)
        else:
            X_base = X_t

        n_obj = len(objectives)
        # Constraint callables index into model outputs (objectives first).
        acq_constraints = []
        for k, con in enumerate(constraints):
            idx = n_obj + k
            bound_std = (con.bound - mus[idx]) / sds[idx]
            if con.upper:  # feasible: value <= bound
                acq_constraints.append(
                    lambda Y, idx=idx, b=bound_std: Y[..., idx] - b)
            else:          # feasible: value >= bound
                acq_constraints.append(
                    lambda Y, idx=idx, b=bound_std: b - Y[..., idx])
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([64]))
        if n_obj == 1:
            y_best = max(
                (1.0 if objectives[0].maximize else -1.0)
                * target.Y[objectives[0].metric][~torch.isnan(
                    target.Y[objectives[0].metric])]
            )
            best_std = (float(y_best) - mus[0]) / sds[0]
            weights = torch.zeros(len(models), dtype=torch.double)
            weights[0] = 1.0
            acq = qLogExpectedImprovement(
                model_list, best_f=best_std, sampler=sampler,
                objective=LinearMCObjective(weights),
                constraints=acq_constraints or None)
            acq = self._wrap_location_prior(acq, len(target.X))
            cand, _ = optimize_acqf(acq, bounds=bounds_t, q=q, num_restarts=5,
                                    raw_samples=128, fixed_features=fixed or None)
        else:
            ref = []
            for i, obj in enumerate(objectives):
                y = target.Y[obj.metric]
                y = y[~torch.isnan(y)]
                signed = (1.0 if obj.maximize else -1.0) * y
                ref.append((signed.min().item() - mus[i]) / sds[i] - 0.1)
            acq = qLogNoisyExpectedHypervolumeImprovement(
                model=model_list, ref_point=torch.tensor(ref, dtype=torch.double),
                X_baseline=X_base, sampler=sampler,
                constraints=acq_constraints or None, prune_baseline=True)
            acq = self._wrap_location_prior(acq, len(target.X))
            cand, _ = optimize_acqf(acq, bounds=bounds_t, q=q, num_restarts=5,
                                    raw_samples=128, fixed_features=fixed or None)

        return [self._denormalize(row[:len(self.all_params)]) for row in cand], infos

    def _wrap_location_prior(self, acq, n_target: int):
        if self.location_prior is None:
            return acq
        lp = self.location_prior
        center, width = [], []
        for p in self.all_params:
            lo, hi = self.bounds[p]
            c = lp.center.get(p, self.backfill[p])
            center.append((c - lo) / (hi - lo))
            w = lp.width[p] if isinstance(lp.width, dict) else lp.width
            width.append(w)
        module = _LocationPriorModule(
            torch.tensor(center, dtype=torch.double),
            torch.tensor(width, dtype=torch.double), lp.floor)
        exponent = lp.exponent0 * lp.decay_base ** n_target
        return PriorGuidedAcquisitionFunction(
            acq, module, log=True, prior_exponent=exponent)

    def _unify_inputs(self, models, task_flags, target, objectives, constraints):
        """If some metric models use a task feature and others do not,
        refit the plain ones as single-task MultiTaskGPs so all models
        accept the same input width. No history is added by this refit."""
        if not any(task_flags) or all(task_flags):
            return models
        specs = [(o.metric, 1.0 if o.maximize else -1.0) for o in objectives]
        specs += [(c.metric, 1.0) for c in constraints]
        out = []
        for model, uses_task, (metric, sign) in zip(models, task_flags, specs):
            if uses_task:
                out.append(model)
            else:
                X_t, y_t = self._metric_rows(target, metric)
                y_std = _standardize(sign * y_t)[0]
                refit, _, _ = self._mtgp(X_t, y_std, [])
                out.append(refit)
        return out
