"""Intermediate-chain (structure-exploiting) Bayesian optimization.

Motivation: many intermediate measurements are collected (e.g. emulsion
particle size, DMA modulus features) without a clear way to use them for
the final performance that actually matters (e.g. dirt pickup, scratch
resistance). This module models the chain explicitly:

    inputs --(stage-1 GPs)--> intermediates --(stage-2 GP)--> final
    inputs -------------------(direct path, kept)----------> final

- Stage 1: one GP per intermediate, trained on every record that measured
  that intermediate -- including historical records with no final
  performance. Those records are not wasted.
- Stage 2: GP from (intermediates, inputs) to final performance, trained
  on paired records only (intermediates and final both measured). The
  direct input path is kept because inputs may affect final performance
  through routes the measured intermediates do not capture.
- Candidate selection: expected improvement estimated by Monte Carlo
  propagation -- sample intermediates from stage-1 posteriors, push the
  samples through stage 2, average the improvement. Uncertainty from
  both stages is included.

The relationships between intermediates and final performance do NOT need
to be known in advance; stage 2 learns them from paired data. What must
hold for this to help (check before trusting it):
1. The measured intermediates actually carry much of the inputs' effect
   on final performance (not merely correlate by coincidence).
2. Enough paired records exist to learn stage 2 (rule of thumb: >= 8).
3. Intermediate records are more numerous / cheaper than final tests.
4. Curve-type measurements (e.g. DMA) are first reduced to a few
   features (Tg, modulus at relevant temperatures, loss peak) -- that
   reduction is a domain decision this module cannot make.

Synthetic check (benchmark/run_chain.py): 4 inputs, 2 intermediates,
8 paired + 60 intermediate-only records, 12 rounds, 4 repeats: chain
reached mean best 0.631 vs direct GP 0.609 (optimum ~0.644), i.e. about
the same level in ~4 rounds that direct reached in 12. The synthetic
stage-2 relationship was clean; real-data gain will be smaller and must
be validated by backtesting on historical data (hide final labels,
simulate the optimization loop).

Requires: torch, botorch, gpytorch. Reuses Dataset from transfer_bo.
All datasets must share the same parameter names (target_params).
"""
from __future__ import annotations

import warnings

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood

from transfer_bo import Dataset

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.double)


def _fit_gp(X, y):
    ym, ys = y.mean(), y.std()
    ys = ys if ys > 1e-12 else torch.tensor(1.0)
    gp = SingleTaskGP(X, ((y - ym) / ys).unsqueeze(-1), outcome_transform=None)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp, ym, ys


def _gp_post(gp, ym, ys, X):
    mu_list, var_list = [], []
    with torch.no_grad():
        for i in range(0, len(X), 2000):
            post = gp.posterior(X[i:i + 2000])
            mu_list.append(post.mean.squeeze(-1) * ys + ym)
            var_list.append(post.variance.squeeze(-1) * ys ** 2)
    return torch.cat(mu_list), torch.cat(var_list)


class ChainBO:
    """Suggest candidates using intermediate measurements.

    target_params: input parameter names (order defines Dataset.X columns).
    bounds: {param: (lo, hi)} raw bounds.
    intermediates: names of intermediate metrics in Dataset.Y.
    """

    def __init__(self, target_params, bounds, intermediates, seed=0,
                 pool_size=4000, mc_samples=32):
        self.target_params = list(target_params)
        self.bounds = bounds
        self.intermediates = list(intermediates)
        self.seed = seed
        self.pool_size = pool_size
        self.mc_samples = mc_samples
        self._round = 0

    def _normalize(self, X):
        lo = torch.tensor([self.bounds[p][0] for p in self.target_params])
        hi = torch.tensor([self.bounds[p][1] for p in self.target_params])
        return (X - lo) / (hi - lo)

    def _denormalize_row(self, x_norm):
        return {p: float(self.bounds[p][0]
                         + x_norm[j] * (self.bounds[p][1] - self.bounds[p][0]))
                for j, p in enumerate(self.target_params)}

    @staticmethod
    def _rows(ds: Dataset, metric: str):
        """(X, y) for rows where metric was measured, or None."""
        if metric not in ds.Y:
            return None
        y = ds.Y[metric]
        keep = ~torch.isnan(y)
        if keep.sum() == 0:
            return None
        return ds.X[keep], y[keep]

    def suggest(self, target: Dataset, objective: str,
                sources: list[Dataset] | None = None, q: int = 1,
                maximize: bool = True):
        """Return (candidates, info).

        target: current-project records (paired rows teach stage 2).
        sources: historical records; rows with intermediates but no final
            performance still train stage 1.
        info: paired count, per-intermediate training counts, best observed.
        """
        sources = sources or []
        sign = 1.0 if maximize else -1.0
        cands = []
        cur = target
        info = {}
        for i in range(q):
            cand, one_info = self._suggest_one(cur, objective, sources, sign)
            if i == 0:
                info = one_info  # report real counts, not fantasy-inflated
            cands.append(cand)
            # Fantasy row with median outcomes so batch picks differ.
            new_X = torch.cat([cur.X, torch.tensor(
                [[cand[p] for p in self.target_params]], dtype=torch.double)])
            new_Y = {}
            for m, y in cur.Y.items():
                yy = y[~torch.isnan(y)]
                fill = yy.median() if len(yy) else torch.tensor(0.0)
                new_Y[m] = torch.cat([y, fill.reshape(1).double()])
            cur = Dataset(cur.name, cur.param_names, new_X, new_Y)
        return cands, info

    def _suggest_one(self, target, objective, sources, sign):
        self._round += 1
        g = torch.Generator().manual_seed(self.seed + self._round)

        # Paired rows: objective and all intermediates measured.
        paired_X, paired_M, paired_y = [], [], []
        rows = self._rows(target, objective)
        if rows is None:
            raise ValueError(f"target has no rows with objective {objective!r}")
        X_obj, y_obj = rows
        # Re-derive paired mask on the full target arrays.
        mask = ~torch.isnan(target.Y[objective])
        for m in self.intermediates:
            if m not in target.Y:
                raise ValueError(f"target missing intermediate {m!r}")
            mask &= ~torch.isnan(target.Y[m])
        if mask.sum() < 3:
            raise ValueError(
                f"only {int(mask.sum())} paired rows (intermediates + "
                f"{objective}); stage 2 cannot be learned. Collect paired "
                "measurements first.")
        paired_X = self._normalize(target.X[mask])
        paired_M = torch.stack([target.Y[m][mask]
                                for m in self.intermediates], dim=-1)
        paired_y = sign * target.Y[objective][mask]

        # Stage 1: per intermediate, all records that measured it.
        stage1, counts = [], {}
        for m in self.intermediates:
            Xs, ys_ = [], []
            for ds in [target] + sources:
                r = self._rows(ds, m)
                if r is not None:
                    Xs.append(self._normalize(r[0]))
                    ys_.append(r[1])
            X_all, y_all = torch.cat(Xs), torch.cat(ys_)
            counts[m] = len(y_all)
            stage1.append(_fit_gp(X_all, y_all))

        # Stage 2: (intermediates, inputs) -> final, paired rows only.
        Z = torch.cat([paired_M, paired_X], dim=-1)
        gp_y, ym, ys = _fit_gp(Z, paired_y)
        best_obs = paired_y.max().item()

        # Candidate pool + MC-propagated expected improvement.
        d = len(self.target_params)
        pool = torch.quasirandom.SobolEngine(
            d, scramble=True, seed=self.seed + 1000 + self._round
        ).draw(self.pool_size).double()
        S = self.mc_samples
        ms = []
        for gp_m, mm, msd in stage1:
            mu, var = _gp_post(gp_m, mm, msd, pool)
            eps = torch.randn(S, len(pool), generator=g)
            ms.append(mu.unsqueeze(0) + var.sqrt().unsqueeze(0) * eps)
        M_samp = torch.stack(ms, dim=-1)                       # S x pool x k
        Z_samp = torch.cat(
            [M_samp, pool.unsqueeze(0).expand(S, -1, -1)], dim=-1)
        mu_y, var_y = _gp_post(gp_y, ym, ys, Z_samp.reshape(-1, Z.shape[-1]))
        mu_y, var_y = mu_y.reshape(S, -1), var_y.reshape(S, -1)
        eps = torch.randn(S, len(pool), generator=g)
        y_samp = mu_y + var_y.sqrt() * eps
        ei = torch.clamp(y_samp - best_obs, min=0).mean(dim=0)

        cand = self._denormalize_row(pool[ei.argmax()])
        info = {
            "paired_rows": int(mask.sum()),
            "intermediate_training_counts": counts,
            "best_observed": float(sign * best_obs),
        }
        return cand, info
