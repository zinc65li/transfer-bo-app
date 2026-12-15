"""Smoke tests: missing metric + different ingredients + conflicting
sources + MOO + no target data. Run: python test_transfer_bo.py"""
import torch
from transfer_bo import (Constraint, Dataset, ExpertPrior, LocationPrior,
                         Objective, TransferBO)

torch.manual_seed(0)
BOUNDS = {p: (0.0, 1.0) for p in ["x1", "x2", "x3", "x4", "x5"]}


def make_target(n=12):
    X = torch.rand(n, 4, dtype=torch.double)
    return Dataset("current", ["x1", "x2", "x3", "x4"], X, {
        "obj1": X[:, 0] + X[:, 1],
        "obj2": X[:, 2] - X[:, 3],
        "tracked": X[:, 0] * X[:, 2],
    })


def make_sources():
    # Source A: different ingredients (x5 instead of x3/x4), only obj1.
    Xa = torch.rand(40, 3, dtype=torch.double)
    a = Dataset("hist_A", ["x1", "x2", "x5"], Xa,
                {"obj1": Xa[:, 0] + 0.5 * Xa[:, 1]})
    # Source B: conflicting conclusion for obj1, has obj2 but no tracked.
    Xb = torch.rand(40, 4, dtype=torch.double)
    b = Dataset("hist_B", ["x1", "x2", "x3", "x4"], Xb, {
        "obj1": -(Xb[:, 0] + Xb[:, 1]),
        "obj2": Xb[:, 2] - Xb[:, 3],
    })
    return [a, b]


def main():
    target, sources = make_target(), make_sources()
    bo = TransferBO(["x1", "x2", "x3", "x4"], BOUNDS, sources=sources,
                    ingredient_params=["x1", "x2", "x3", "x4", "x5"])
    assert bo.backfill["x5"] == 0.0  # absent ingredient = 0, not midpoint

    # 1. Single objective, history missing obj2/tracked in source A.
    cand, infos = bo.suggest(target, [Objective("obj1")], q=2)
    assert len(cand) == 2 and set(cand[0]) == {"x1", "x2", "x3", "x4"}
    print("single-obj OK:", infos[0].choice, infos[0].sources_used,
          "cv plain/mtgp:", infos[0].cv_rank_corr_plain,
          infos[0].cv_rank_corr_mtgp)

    # 2. MOO: obj2 history only in source B; tracked metric never modeled.
    cand, infos = bo.suggest(
        target, [Objective("obj1"), Objective("obj2", maximize=False)], q=2)
    assert len(cand) == 2
    for i in infos:
        print("moo", i.metric, i.choice, i.sources_used)

    # 3. Constraint on tracked metric (history has none -> plain model).
    cand, infos = bo.suggest(
        target, [Objective("obj1")],
        constraints=[Constraint("tracked", bound=0.8, upper=True)], q=1)
    assert len(cand) == 1
    print("constraint OK:", [(i.metric, i.choice) for i in infos])

    # 4. No current data -> Sobol.
    empty = Dataset("current", ["x1", "x2", "x3", "x4"],
                    torch.empty(0, 4, dtype=torch.double), {})
    cand, infos = bo.suggest(empty, [Objective("obj1")], q=3)
    assert len(cand) == 3 and infos == []
    print("sobol OK:", cand[0])
    # 5. Helpful expert: predicts obj1 shape correctly.
    bo_e = TransferBO(["x1", "x2", "x3", "x4"], BOUNDS, sources=[],
                      expert_priors=[ExpertPrior(
                          "obj1", lambda X: X[:, 0] + X[:, 1], name="good")])
    cand, infos = bo_e.suggest(target, [Objective("obj1")], q=1)
    print("helpful expert:", infos[0].choice, "a=", infos[0].expert_weight_a,
          "cv plain/expert:", infos[0].cv_rank_corr_plain,
          infos[0].cv_rank_corr_expert)

    # 6. Misleading expert: predicts obj1 exactly backwards.
    bo_m = TransferBO(["x1", "x2", "x3", "x4"], BOUNDS, sources=[],
                      expert_priors=[ExpertPrior(
                          "obj1", lambda X: -(X[:, 0] + X[:, 1]), name="bad")])
    cand, infos = bo_m.suggest(target, [Objective("obj1")], q=1)
    print("misleading expert:", infos[0].choice, "a=", infos[0].expert_weight_a,
          "cv plain/expert:", infos[0].cv_rank_corr_plain,
          infos[0].cv_rank_corr_expert)
    assert infos[0].choice == "plain", "misleading expert must be rejected"
    # 7. Location prior (piBO) with single objective and with MOO.
    lp = LocationPrior(center={"x1": 0.8, "x2": 0.8, "x3": 0.5, "x4": 0.5},
                       width=0.25)
    bo_l = TransferBO(["x1", "x2", "x3", "x4"], BOUNDS, sources=[],
                      location_prior=lp)
    cand, _ = bo_l.suggest(target, [Objective("obj1")], q=2)
    assert len(cand) == 2
    print("location prior single-obj OK:", cand[0])
    cand, _ = bo_l.suggest(
        target, [Objective("obj1"), Objective("obj2", maximize=False)], q=2)
    assert len(cand) == 2
    print("location prior MOO OK:", cand[0])
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
