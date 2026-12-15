"""Smoke tests for chain_bo. Run: python test_chain_bo.py"""
import torch

from chain_bo import ChainBO
from transfer_bo import Dataset

torch.set_default_dtype(torch.double)
PARAMS = ["x1", "x2", "x3", "x4"]
BOUNDS = {p: (0.0, 1.0) for p in PARAMS}


def intermediates(X):
    m1 = torch.sin(3 * X[:, 0]) + X[:, 1]
    m2 = torch.exp(X[:, 2]) - X[:, 3]
    return m1, m2


def final(X):
    m1, m2 = intermediates(X)
    return -(m1 - 1.0) ** 2 - 0.5 * (m2 - 0.5) ** 2 + 0.2 * X[:, 3]


def sobol(n, seed):
    return torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(n).double()


def main():
    torch.manual_seed(0)
    Xp = sobol(10, 1)
    m1, m2 = intermediates(Xp)
    target = Dataset("current", PARAMS, Xp,
                     {"particle_size": m1, "modulus": m2, "scratch": final(Xp)})
    Xi = sobol(60, 2)
    m1i, m2i = intermediates(Xi)
    # Historical records: intermediates only, final not measured.
    hist = Dataset("hist", PARAMS, Xi,
                   {"particle_size": m1i, "modulus": m2i,
                    "scratch": torch.full((60,), float("nan"))})

    bo = ChainBO(PARAMS, BOUNDS, intermediates=["particle_size", "modulus"])
    cand, info = bo.suggest(target, "scratch", sources=[hist], q=2)
    assert len(cand) == 2
    assert info["paired_rows"] == 10
    assert info["intermediate_training_counts"]["particle_size"] == 70
    print("chain suggest OK:", cand[0], info)

    # Too few paired rows must raise a clear error.
    few = Dataset("few", PARAMS, Xp[:2],
                  {"particle_size": m1[:2], "modulus": m2[:2],
                   "scratch": final(Xp[:2])})
    try:
        bo.suggest(few, "scratch")
        raise AssertionError("expected ValueError for too few paired rows")
    except ValueError as e:
        print("paired-row guard OK:", e)
    print("ALL CHAIN TESTS PASSED")


if __name__ == "__main__":
    main()
