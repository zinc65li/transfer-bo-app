"""Multi-objective transfer (assistant-added synthetic design).

Two conflicting target objectives. One historical dataset (60 points) with
both objectives recorded: helpful for objective 1 (corr ~ +0.65), weaker /
partly wrong for objective 2 (corr ~ +0.32).
Methods: plain_moo (independent GPs), mtgp_moo (per-objective multi-task GP).
Metric: hypervolume of true objective values, ref point (1.2, 0.2).
8 initial points, 16 rounds, 5 seeds, identical initial points/noise.
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import torch
import run_demo as base
from run_demo import sobol, std, fit, NOISE, N_SOURCE, N_INIT
from botorch.models import SingleTaskGP, MultiTaskGP, ModelListGP
from botorch.acquisition.multi_objective import qLogNoisyExpectedHypervolumeImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.hypervolume import Hypervolume

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
REF = torch.tensor([1.2, 0.2], dtype=torch.double)

def obj1_target(x):
    return base.f_target(x)

def obj2_target(x):
    x1, x2, x3, x4 = [x[..., i] for i in range(4)]
    return (3.0 * torch.exp(-((x1 - 0.35) ** 2 + (x3 - 0.75) ** 2) / 0.07)
            + 1.2 * torch.exp(-((x2 - 0.6) ** 2 + (x4 - 0.4) ** 2) / 0.10)
            - 0.6 * (x2 - 0.5) ** 2)

def obj1_source(x):
    return base.f_source(x)

def obj2_source(x):
    x1, x2, x3, x4 = [x[..., i] for i in range(4)]
    base2 = (3.0 * torch.exp(-((x1 - 0.45) ** 2 + (x3 - 0.45) ** 2) / 0.07)
             + 1.2 * torch.exp(-((x2 - 0.6) ** 2 + (x4 - 0.4) ** 2) / 0.10)
             - 0.6 * (x2 - 0.5) ** 2)
    return 0.85 * base2 + 0.5

TARGET_OBJS = [obj1_target, obj2_target]
SOURCE_OBJS = [obj1_source, obj2_source]

def true_Y(X):
    return torch.stack([f(X) for f in TARGET_OBJS], dim=-1)

def hypervolume(X):
    Y = true_Y(X)
    Y = Y[(Y > REF).all(dim=-1)]
    if len(Y) == 0:
        return 0.0
    # pareto filter
    keep = torch.ones(len(Y), dtype=torch.bool)
    for i in range(len(Y)):
        if ((Y >= Y[i]).all(dim=-1) & (Y > Y[i]).any(dim=-1)).any():
            keep[i] = False
    return float(Hypervolume(REF).compute(Y[keep]))

def run_seed(seed):
    g = torch.Generator().manual_seed(3000 + seed)
    Xs = sobol(N_SOURCE, seed)
    Ys = torch.stack([f(Xs) + NOISE * torch.randn(N_SOURCE, generator=g)
                      for f in SOURCE_OBJS], dim=-1)
    Ys_std = torch.stack([std(Ys[:, i])[0] for i in range(2)], dim=-1)
    X0 = sobol(N_INIT, 500 + seed)
    noise = NOISE * torch.randn(200, 2, generator=g)

    results = {}
    for method in ["plain_moo", "mtgp_moo"]:
        X = X0.clone()
        Y = true_Y(X) + noise[:N_INIT]
        hv = [hypervolume(X)]
        for r in range(ROUNDS):
            Y_std = torch.empty_like(Y)
            means, sds = [], []
            for i in range(2):
                Y_std[:, i], m, s = std(Y[:, i])
                means.append(m); sds.append(s)
            ref_std = (REF - torch.stack(means)) / torch.stack(sds)
            if method == "plain_moo":
                models = [fit(SingleTaskGP(X, Y_std[:, i:i+1], outcome_transform=None))
                          for i in range(2)]
                model = ModelListGP(*models)
                X_base = X
                bounds = torch.stack([torch.zeros(4), torch.ones(4)])
                fixed = None
            else:
                models = []
                for i in range(2):
                    Xall = torch.cat([torch.cat([X, torch.zeros(len(X), 1)], dim=1),
                                      torch.cat([Xs, torch.ones(len(Xs), 1)], dim=1)])
                    Yall = torch.cat([Y_std[:, i], Ys_std[:, i]]).unsqueeze(-1)
                    models.append(fit(MultiTaskGP(Xall, Yall, task_feature=-1,
                                                  output_tasks=[0],
                                                  outcome_transform=None)))
                model = ModelListGP(*models)
                X_base = torch.cat([X, torch.zeros(len(X), 1)], dim=1)
                bounds = torch.stack([torch.zeros(5), torch.ones(5)])
                fixed = {4: 0.0}
            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([64]))
            acq = qLogNoisyExpectedHypervolumeImprovement(
                model=model, ref_point=ref_std, X_baseline=X_base,
                sampler=sampler, prune_baseline=True)
            cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=3,
                                    raw_samples=64, options={"maxiter": 80},
                                    fixed_features=fixed)
            cand = cand[0, :4].detach()
            X = torch.cat([X, cand.unsqueeze(0)])
            Y = torch.cat([Y, true_Y(cand.unsqueeze(0)) + noise[N_INIT + r:N_INIT + r + 1]])
            hv.append(hypervolume(X))
        results[method] = {"hypervolume": hv}
        print(f"seed {seed} {method}: HV {hv[0]:.3f} -> {hv[-1]:.3f}", flush=True)
    return results

if __name__ == "__main__":
    t0 = time.time()
    res = [run_seed(s) for s in range(SEEDS)]
    json.dump({"seeds": res, "rounds": ROUNDS, "runtime_s": time.time() - t0},
              open("results_moo.json", "w"))
    print("done", time.time() - t0)
