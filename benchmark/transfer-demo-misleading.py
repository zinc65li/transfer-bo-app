"""Synthetic transfer-learning BO comparison (assistant-added design choices).

Methods: (1) plain GP on target data only
         (2) multi-task GP (Ax BOTL mechanism): source+target as two tasks
         (3) mean-function transfer: y_target = a * mu_source(x) + b + delta_GP(x)
Design choices (all assistant-added, synthetic): 4 params in [0,1]^4;
60 source points; 8 initial target points; 16 sequential rounds; noise sd 0.05;
source/target share main peak + one interaction, target optimum shifted,
x3 preference reversed, target = 0.8*base + 1.0 (different test method).
Each task standardized separately. 6 seeds, same initial points/noise per seed
across methods.
"""
import json, time, warnings
warnings.filterwarnings("ignore")
import torch
from torch.quasirandom import SobolEngine
from botorch.models import SingleTaskGP, MultiTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.means import Mean
from torch.nn import Parameter
import torch.nn.functional as F

torch.set_default_dtype(torch.double)
NOISE = 0.05
N_SOURCE, N_INIT, ROUNDS, SEEDS = 60, 8, 16, 6
TARGET_MAX = 4.583  # approx from dense random search

def f_source(x):
    # MISLEADING historical dataset: optimum in opposite corner,
    # interaction sign flipped; corr with target approx -0.34
    x1, x2, x3, x4 = [x[..., i] for i in range(4)]
    return (3.0 * torch.exp(-((x1 - 0.20) ** 2 + (x2 - 0.80) ** 2) / 0.07)
            + 1.5 * torch.exp(-((x3 - 0.85) ** 2 + (x4 - 0.5) ** 2) / 0.10)
            - 1.2 * (x1 - 0.5) * (x2 - 0.5) - 0.8 * (x4 - 0.5) ** 2)

def f_target(x):
    x1, x2, x3, x4 = [x[..., i] for i in range(4)]
    base = (3.0 * torch.exp(-((x1 - 0.65) ** 2 + (x2 - 0.45) ** 2) / 0.07)
            + 1.5 * torch.exp(-((x3 - 0.30) ** 2 + (x4 - 0.5) ** 2) / 0.10)
            + 1.2 * (x1 - 0.5) * (x2 - 0.5) - 0.8 * (x4 - 0.5) ** 2)
    return 0.8 * base + 1.0

def sobol(n, seed):
    return SobolEngine(4, scramble=True, seed=seed).draw(n).double()

def std(y):
    return (y - y.mean()) / y.std(), y.mean(), y.std()

class SourceMean(Mean):
    """a * mu_source(x) + b, source GP frozen, a>0 learnable."""
    def __init__(self, source_model):
        super().__init__()
        self.source_model = source_model
        for p in self.source_model.parameters():
            p.requires_grad_(False)
        self.raw_a = Parameter(torch.tensor(-0.43))  # softplus -> ~0.5
        self.b = Parameter(torch.tensor(0.0))
    @property
    def a(self):
        return F.softplus(self.raw_a)
    def forward(self, x):
        with torch.no_grad():
            pass
        self.source_model.eval()
        mu = self.source_model.posterior(x).mean.squeeze(-1)
        return self.a * mu + self.b

def fit(model):
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model

def next_point(model, best_f, fixed=None):
    acq = LogExpectedImprovement(model, best_f=best_f)
    d = 5 if fixed else 4
    bounds = torch.stack([torch.zeros(d), torch.ones(d)])
    cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=3,
                            raw_samples=64, options={"maxiter": 80}, fixed_features=fixed)
    return cand[0, :4].detach()

def run_seed(seed):
    g = torch.Generator().manual_seed(1000 + seed)
    Xs = sobol(N_SOURCE, seed)
    ys = f_source(Xs) + NOISE * torch.randn(N_SOURCE, generator=g)
    ys_std, _, _ = std(ys)
    X0 = sobol(N_INIT, 500 + seed)
    # pre-draw target noise stream so methods share noise by evaluation order
    noise_stream = NOISE * torch.randn(200, generator=g)

    # frozen source GP for mean transfer (fit once per seed)
    src_gp = fit(SingleTaskGP(Xs, ys_std.unsqueeze(-1), outcome_transform=None))
    src_gp.eval()

    results = {}
    for method in ["mtgp", "mean"]:
        X = X0.clone()
        y = f_target(X) + noise_stream[:N_INIT]
        best_true = [f_target(X).max().item()]
        learned = []
        for r in range(ROUNDS):
            y_std, ym, ysd = std(y)
            if method == "plain":
                model = fit(SingleTaskGP(X, y_std.unsqueeze(-1), outcome_transform=None))
                cand = next_point(model, y_std.max())
            elif method == "mtgp":
                Xt = torch.cat([X, torch.zeros(len(X), 1)], dim=1)
                Xsrc = torch.cat([Xs, torch.ones(len(Xs), 1)], dim=1)
                Xall = torch.cat([Xt, Xsrc])
                Yall = torch.cat([y_std, ys_std]).unsqueeze(-1)
                model = fit(MultiTaskGP(Xall, Yall, task_feature=-1,
                                        output_tasks=[0], outcome_transform=None))
                cand = next_point(model, y_std.max(), fixed={4: 0.0})
                # task correlation
                try:
                    tc = model.covar_module.task_covar_module.covar_matrix
                    corr = (tc[0, 1] / (tc[0, 0] * tc[1, 1]).sqrt()).item()
                    learned.append(corr)
                except Exception:
                    pass
            else:
                mean_mod = SourceMean(src_gp)
                model = fit(SingleTaskGP(X, y_std.unsqueeze(-1),
                                         mean_module=mean_mod, outcome_transform=None))
                cand = next_point(model, y_std.max())
                learned.append(mean_mod.a.item())
            X = torch.cat([X, cand.unsqueeze(0)])
            y = torch.cat([y, f_target(cand.unsqueeze(0)) + noise_stream[N_INIT + r:N_INIT + r + 1]])
            best_true.append(f_target(X).max().item())
        results[method] = {"best_true": best_true, "learned": learned,
                           "final_X": X.tolist()}
        print(f"seed {seed} {method}: best {best_true[0]:.3f} -> {best_true[-1]:.3f}",
              flush=True)
    return results

if __name__ == "__main__":
    t0 = time.time()
    all_res = [run_seed(s) for s in range(SEEDS)]
    out = {"target_max": TARGET_MAX, "n_init": N_INIT, "rounds": ROUNDS,
           "seeds": all_res, "runtime_s": time.time() - t0}
    with open("results_misleading.json", "w") as fh:
        json.dump(out, fh)
    print("done in", out["runtime_s"], "s")
