"""Intermediate-chain (structure-exploiting) BO prototype.

Synthetic system: 4 inputs -> 2 intermediates -> final performance,
plus a small direct input->final path.
Data: 8 paired samples (intermediates + final), 60 intermediate-only
samples. 12 sequential rounds, 4 seeds.
Methods:
  direct       GP inputs->final, paired data only
  chain        GP inputs->each intermediate (all data) + GP intermediates
               (+inputs) -> final (paired); EI by MC propagation
  chain_paired chain but intermediate models use paired data only
               (ablation: value of intermediate-only records)
Candidate selection: common 20000-point Sobol pool each round for all
methods (same pool), EI computed per method.
"""
import json, time, warnings
warnings.filterwarnings("ignore")
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood

torch.set_default_dtype(torch.double)
NOISE_M, NOISE_Y, N_INIT, N_INTER, ROUNDS, SEEDS = 0.05, 0.05, 8, 60, 12, 4

def intermediates(X):
    m1 = torch.sin(3 * X[:, 0]) + 2 * (X[:, 1] - 0.5) ** 2 + X[:, 2]
    m2 = torch.exp(X[:, 1]) - 1.5 * X[:, 3] + torch.sin(2 * X[:, 2] * X[:, 0])
    return torch.stack([m1, m2], dim=-1)

def final_from(X, M):
    return (-(M[:, 0] - 1.2) ** 2 - 0.7 * (M[:, 1] - 0.3) ** 2
            + 0.5 * M[:, 0] * M[:, 1] + 0.3 * X[:, 3])

def f_final(X):
    return final_from(X, intermediates(X))

def sobol(n, seed, d=4):
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n).double()

def fit_gp(X, y):
    ym, ys = y.mean(), y.std()
    gp = SingleTaskGP(X, ((y - ym) / ys).unsqueeze(-1), outcome_transform=None)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp, ym, ys

def gp_post(gp, ym, ys, X):
    with torch.no_grad():
        post = gp.posterior(X)
        return post.mean.squeeze(-1) * ys + ym, post.variance.squeeze(-1) * ys ** 2

def ei_from_samples(samples, best):
    imp = torch.clamp(samples - best, min=0)
    return imp.mean(dim=0)

def run_seed(seed, method):
    g = torch.Generator().manual_seed(2000 + seed)
    Xp = sobol(N_INIT, 600 + seed)                 # paired
    Xi = sobol(N_INTER, 700 + seed)                # intermediate-only
    Mp = intermediates(Xp) + NOISE_M * torch.randn(N_INIT, 2, generator=g)
    Mi = intermediates(Xi) + NOISE_M * torch.randn(N_INTER, 2, generator=g)
    y = f_final(Xp) + NOISE_Y * torch.randn(N_INIT, generator=g)
    noise_stream = NOISE_Y * torch.randn(200, generator=g)
    mnoise_stream = NOISE_M * torch.randn(200, 2, generator=g)
    best_true = [f_final(Xp).max().item()]
    for r in range(ROUNDS):
        pool = sobol(4000, 800 + seed * 100 + r)
        best_obs = y.max().item()
        if method == "direct":
            gp, ym, ys = fit_gp(Xp, y)
            mu, var = gp_post(gp, ym, ys, pool)
            sd = var.sqrt()
            z = (mu - best_obs) / sd.clamp(min=1e-9)
            ei = (mu - best_obs) * torch.distributions.Normal(0, 1).cdf(z) \
                + sd * torch.exp(-0.5 * z ** 2) / (2 * torch.pi) ** 0.5
        else:
            if method == "chain":
                Xa = torch.cat([Xp, Xi]); Ma = torch.cat([Mp, Mi])
            else:
                Xa, Ma = Xp, Mp
            # stage 2: final from intermediates + inputs (paired only)
            Zp = torch.cat([Mp, Xp], dim=-1)
            gp_y, ym, ys = fit_gp(Zp, y)
            # stage 1 models
            stage1 = [fit_gp(Xa, Ma[:, j]) for j in range(2)]
            S = 32
            ms = []
            for gp_m, mm, msd in stage1:
                mu, var = gp_post(gp_m, mm, msd, pool)
                eps = torch.randn(S, len(pool), generator=g)
                ms.append(mu.unsqueeze(0) + var.sqrt().unsqueeze(0) * eps)
            M_samp = torch.stack(ms, dim=-1)            # S x pool x 2
            Z_samp = torch.cat([M_samp, pool.unsqueeze(0).expand(S, -1, -1)], dim=-1)
            mu_list, var_list = [], []
            Z_flat = Z_samp.reshape(-1, 6)
            with torch.no_grad():
                for i in range(0, len(Z_flat), 2000):
                    post = gp_y.posterior(Z_flat[i:i+2000])
                    mu_list.append(post.mean.squeeze(-1) * ys + ym)
                    var_list.append(post.variance.squeeze(-1) * ys ** 2)
            mu_y = torch.cat(mu_list).reshape(S, -1)
            var_y = torch.cat(var_list).reshape(S, -1)
            eps = torch.randn(S, len(pool), generator=g)
            y_samp = mu_y + var_y.sqrt() * eps
            ei = ei_from_samples(y_samp, best_obs)
        cx = pool[ei.argmax()].unsqueeze(0)
        Xp = torch.cat([Xp, cx])
        Mp = torch.cat([Mp, intermediates(cx) + mnoise_stream[r:r+1]])
        y = torch.cat([y, f_final(cx) + noise_stream[r:r+1]])
        best_true.append(f_final(Xp).max().item())
    return best_true

if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for method in ["chain", "chain_paired"]:
        out[method] = [run_seed(s, method) for s in range(SEEDS)]
        for s, c in enumerate(out[method]):
            print(method, s, f"{c[0]:.3f} -> {c[-1]:.3f}", flush=True)
    json.dump(out, open("results_chain.json", "w"))
    print("done", time.time() - t0)
