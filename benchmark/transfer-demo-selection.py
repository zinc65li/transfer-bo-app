"""BOTL with Ax-style model selection (approximation).

Each round: fit plain GP and multi-task GP; compare leave-one-out CV
rank correlation (Spearman) on target data; generate candidate with winner.
Approximation vs Ax: Ax refits per CV fold; here LOO predictive means use
the closed-form GP identity with hyperparameters from the full-data fit.
Same seeds / initial points / noise stream as run_demo.py.
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import torch
import run_demo as base
from run_demo import f_target, sobol, std, fit, next_point, NOISE, N_SOURCE, N_INIT, ROUNDS, SEEDS
from botorch.models import SingleTaskGP, MultiTaskGP

def f_misleading(x):
    x1, x2, x3, x4 = [x[..., i] for i in range(4)]
    return (3.0 * torch.exp(-((x1 - 0.20) ** 2 + (x2 - 0.80) ** 2) / 0.07)
            + 1.5 * torch.exp(-((x3 - 0.85) ** 2 + (x4 - 0.5) ** 2) / 0.10)
            - 1.2 * (x1 - 0.5) * (x2 - 0.5) - 0.8 * (x4 - 0.5) ** 2)

def spearman(a, b):
    def ranks(v):
        order = v.argsort()
        r = torch.empty_like(order, dtype=torch.double)
        r[order] = torch.arange(len(v), dtype=torch.double)
        return r
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = (ra.norm() * rb.norm())
    return (ra @ rb / denom).item() if denom > 0 else 0.0

def loo_pred_plain(model, X, y):
    model.eval()
    with torch.no_grad():
        mean = model.mean_module(X).squeeze(-1)
        K = model.covar_module(X).evaluate()
        K = K + torch.eye(len(X), dtype=torch.double) * model.likelihood.noise.item()
        r = y - mean
        Kinv = torch.linalg.inv(K)
        alpha = Kinv @ r
        return mean + r - alpha / torch.diag(Kinv)

def loo_pred_mtgp(model, Xall, Yall, n_target):
    model.eval()
    with torch.no_grad():
        tasks = Xall[:, -1].long()
        mean_all = model.mean_module(Xall)  # (n, n_tasks)
        mean = mean_all[torch.arange(len(Xall)), tasks]
        K = model.covar_module(Xall).evaluate()
        noise = model.likelihood.noise.detach()[tasks]
        K = K + torch.diag(noise)
        r = Yall.squeeze(-1) - mean
        Kinv = torch.linalg.inv(K)
        alpha = Kinv @ r
        loo = mean + r - alpha / torch.diag(Kinv)
        return loo[:n_target]

def run_seed(seed, f_source):
    g = torch.Generator().manual_seed(1000 + seed)
    Xs = sobol(N_SOURCE, seed)
    ys = f_source(Xs) + NOISE * torch.randn(N_SOURCE, generator=g)
    ys_std, _, _ = std(ys)
    X = sobol(N_INIT, 500 + seed)
    noise_stream = NOISE * torch.randn(200, generator=g)
    y = f_target(X) + noise_stream[:N_INIT]
    best_true = [f_target(X).max().item()]
    choices, scores = [], []
    for r in range(ROUNDS):
        y_std, _, _ = std(y)
        plain = fit(SingleTaskGP(X, y_std.unsqueeze(-1), outcome_transform=None))
        Xt = torch.cat([X, torch.zeros(len(X), 1)], dim=1)
        Xsrc = torch.cat([Xs, torch.ones(len(Xs), 1)], dim=1)
        Xall = torch.cat([Xt, Xsrc])
        Yall = torch.cat([y_std, ys_std]).unsqueeze(-1)
        mtgp = fit(MultiTaskGP(Xall, Yall, task_feature=-1,
                               output_tasks=[0], outcome_transform=None))
        s_plain = spearman(loo_pred_plain(plain, X, y_std), y_std)
        s_mtgp = spearman(loo_pred_mtgp(mtgp, Xall, Yall, len(X)), y_std)
        scores.append([s_plain, s_mtgp])
        if s_mtgp >= s_plain:
            choices.append("mtgp")
            cand = next_point(mtgp, y_std.max(), fixed={4: 0.0})
        else:
            choices.append("plain")
            cand = next_point(plain, y_std.max())
        X = torch.cat([X, cand.unsqueeze(0)])
        y = torch.cat([y, f_target(cand.unsqueeze(0)) + noise_stream[N_INIT + r:N_INIT + r + 1]])
        best_true.append(f_target(X).max().item())
    print(f"seed {seed} botl_sel: best {best_true[0]:.3f} -> {best_true[-1]:.3f} "
          f"mtgp chosen {choices.count('mtgp')}/{ROUNDS}", flush=True)
    return {"best_true": best_true, "choices": choices, "scores": scores}

if __name__ == "__main__":
    scenario = sys.argv[1]
    f_source = base.f_source if scenario == "helpful" else f_misleading
    t0 = time.time()
    res = [run_seed(s, f_source) for s in range(SEEDS)]
    out = {"scenario": scenario, "seeds": res, "runtime_s": time.time() - t0}
    with open(f"results_selection_{scenario}.json", "w") as fh:
        json.dump(out, fh)
    print("done", scenario, out["runtime_s"])
