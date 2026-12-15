"""Expert-prior benchmark using transfer_bo module.
Helpful expert = source function; misleading expert = opposite-corner function.
4 seeds, 8 initial + 12 rounds, same initial points/noise as earlier runs.
Plain curve reused from results.json (same initial points/noise)."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/hatch/workspace/transfer-bo-app")
import torch
import run_demo as base
from run_demo import f_target, sobol, NOISE, N_INIT
from run_selection import f_misleading
from transfer_bo import Dataset, ExpertPrior, Objective, TransferBO

ROUNDS, SEEDS = 12, 4
BOUNDS = {f"x{i}": (0.0, 1.0) for i in range(1, 5)}
PARAMS = [f"x{i}" for i in range(1, 5)]

def run_seed(seed, expert_fn):
    g = torch.Generator().manual_seed(1000 + seed)
    _ = NOISE * torch.randn(60, generator=g)  # align noise stream with earlier runs
    X = sobol(N_INIT, 500 + seed)
    noise_stream = NOISE * torch.randn(200, generator=g)
    y = f_target(X) + noise_stream[:N_INIT]
    bo = TransferBO(PARAMS, BOUNDS, sources=[],
                    expert_priors=[ExpertPrior("obj", expert_fn)])
    best = [f_target(X).max().item()]
    choices, weights = [], []
    for r in range(ROUNDS):
        target = Dataset("current", PARAMS, X, {"obj": y})
        cand, infos = bo.suggest(target, [Objective("obj")], q=1)
        choices.append(infos[0].choice)
        weights.append(infos[0].expert_weight_a)
        cx = torch.tensor([[cand[0][p] for p in PARAMS]], dtype=torch.double)
        X = torch.cat([X, cx])
        y = torch.cat([y, f_target(cx) + noise_stream[N_INIT + r:N_INIT + r + 1]])
        best.append(f_target(X).max().item())
    return {"best_true": best, "choices": choices, "weights": weights}

if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for label, fn in [("expert_helpful", base.f_source),
                      ("expert_misleading", f_misleading)]:
        out[label] = [run_seed(s, fn) for s in range(SEEDS)]
        for s, res in enumerate(out[label]):
            print(label, s, f"{res['best_true'][0]:.3f} -> {res['best_true'][-1]:.3f}",
                  "expert chosen", res["choices"].count("expert"), "/", ROUNDS,
                  flush=True)
    json.dump(out, open("results_expert.json", "w"))
    print("done", time.time() - t0)
