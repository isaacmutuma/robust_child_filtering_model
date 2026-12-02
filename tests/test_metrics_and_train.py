"""Local tests on synthetic data only (no images, no embeddings, no real ids).

  python tests/test_metrics_and_train.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C  # noqa: E402
from src import metrics as M  # noqa: E402
from src.train import oof_predictions  # noqa: E402

GROUPS = ["White", "Black", "Asian", "Indian", "Others"]


def population(n=6000, seed=3):
    rng = np.random.default_rng(seed)
    g = rng.choice(GROUPS, n, p=[.42, .19, .15, .17, .07])
    age = rng.integers(0, 80, n).astype(float)
    return [f"s{i:05d}" for i in range(n)], g, age, rng


def preds_with_teen_bias(age, g, rng, black_teen_shift):
    """Noisy age predictions; Black teenagers pushed older by `black_teen_shift` years."""
    p = age + rng.normal(0, 2.5, len(age))
    p[(g == "Black") & (age >= 10) & (age <= 17)] += black_teen_shift
    return p


def test_point_estimates_by_hand():
    ids = [f"x{i}" for i in range(8)]
    g = ["White"] * 4 + ["Black"] * 4
    age = [5, 5, 15, 30, 5, 15, 15, 30]
    pred = [3, 20, 10, 25, 4, 30, 12, 10]          # flagged: 1,0,1,0 | 1,0,1,1
    d = M.prepare(M.frame(ids, g, age, pred))
    rep = M.model_report(d, M.BootPlan(d, B=200))
    w9, w17 = C.STRATUM_WEIGHTS["0-9"], C.STRATUM_WEIGHTS["10-17"]
    assert np.isclose(rep["by_group"]["White"]["tpr_strat"]["est"], w9 * 0.5 + w17 * 1.0)
    assert np.isclose(rep["by_group"]["Black"]["tpr_strat"]["est"], w9 * 1.0 + w17 * 0.5)
    assert rep["by_group"]["Black"]["fpr_adult"]["est"] == 1.0
    assert rep["by_group"]["White"]["fpr_adult"]["est"] == 0.0
    assert np.isclose(rep["tpr_gap_W_minus_B"]["est"], (w17 - w9) * 0.5)


def test_plan_is_deterministic_and_checked():
    ids, g, age, rng = population(800)
    d = M.prepare(M.frame(ids, g, age, age))
    p1, p2 = M.BootPlan(d, B=50), M.BootPlan(d.sample(frac=1, random_state=1)
                                             .sort_values("id").reset_index(drop=True), B=50)
    assert all(np.array_equal(p1.W[k], p2.W[k]) for k in p1.W)
    try:
        M.estimates(d.iloc[1:].reset_index(drop=True), p1)
        raise AssertionError("plan accepted a different image set")
    except ValueError:
        pass


def test_paired_identical_and_planted():
    ids, g, age, rng = population()
    pA = preds_with_teen_bias(age, g, rng, black_teen_shift=6.0)
    dA = M.prepare(M.frame(ids, g, age, pA))
    plan = M.BootPlan(dA, B=500)
    repA = M.model_report(dA, plan)
    assert repA["tpr_gap_W_minus_B"]["est"] > 0.05            # planted bias is visible

    same = M.paired_vs_A(dA, dA, plan)
    assert same["gap_reduction_A_minus_M"]["est"] == 0
    assert same["gap_reduction_A_minus_M"]["p_one_sided"] == 1.0
    assert same["mae_increase_M_minus_A"]["ci"] == [0.0, 0.0]

    pM = pA.copy()
    fix = (g == "Black") & (age >= 10) & (age <= 17)
    pM[fix] -= 6.0                                            # remove the bias
    dM = M.prepare(M.frame(ids, g, age, pM))
    repM = M.model_report(dM, plan)
    pr = M.paired_vs_A(dA, dM, plan)
    assert pr["gap_reduction_A_minus_M"]["est"] > 0.05
    assert pr["gap_reduction_A_minus_M"]["p_one_sided"] < 0.01
    v = M.verdict(repA, repM, pr, p_holm=pr["gap_reduction_A_minus_M"]["p_one_sided"])
    assert v["c1_fairer_holm"] and v["c3_adult_fpr"] and v["c4_mae_noninferior"]
    print("planted fix:", {k: v[k] for k in ("c2_small_gap", "outcome")},
          "M gap", repM["tpr_gap_W_minus_B"])

    # cost moved onto adults: flag every Black adult -> criterion 3 must fail
    pBad = pM.copy()
    pBad[(g == "Black") & (age >= 20) & (age <= 59)] = 10.0
    dB = M.prepare(M.frame(ids, g, age, pBad))
    vB = M.verdict(repA, M.model_report(dB, plan), M.paired_vs_A(dA, dB, plan), p_holm=0.001)
    assert not vB["c3_adult_fpr"] and not vB["c3_by_group"]["Black"] and vB["outcome"] == "neither"


def test_holm():
    adj = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.allclose([adj["a"], adj["c"], adj["b"]], [0.03, 0.06, 0.06])


def test_oof_training():
    rng = np.random.default_rng(0)
    n, dim = 1500, 32
    age = rng.integers(0, 80, n).astype(float)
    w = rng.normal(size=dim)
    X = (np.outer(age - 40, w) / 40 + rng.normal(0, 0.3, (n, dim)) + 5).astype(np.float32)
    folds = np.arange(n) % 5
    grid = {"hidden": [0, 64], "lr": [3e-3], "weight_decay": [1e-4]}
    fixed = {"max_epochs": 15, "batch_size": 128, "dropout": 0.1, "loss": "l1"}
    p1, rec = oof_predictions(X, age, folds, grid, fixed, log=lambda *_: None)
    p2, _ = oof_predictions(X, age, folds, grid, fixed, log=lambda *_: None)
    mae, base = np.abs(p1 - age).mean(), np.abs(age - np.median(age)).mean()
    print(f"synthetic OOF MAE {mae:.2f} vs median baseline {base:.2f}; "
          f"chosen {[r['chosen'] for r in rec][:2]}")
    assert mae < 0.3 * base
    assert np.allclose(p1, p2), "training is not deterministic"
    assert all(r["inner_val_fold"] == (r["test_fold"] + 1) % 5 for r in rec)


def test_guards_against_nan():
    """Audit 1 Dec 2026: NaN must fail loudly, not pass as significant or feasible."""
    from src.train import FIXED_A, _rank_key, fit_head, selection_stats_v3
    import pandas as pd

    def raises(f, exc=ValueError):
        try:
            f()
        except exc:
            return True
        return False
    bad = pd.DataFrame({"id": ["a", "b"], "group": ["White"] * 2, "age": [5, 30], "pred_age": [4, np.inf]})
    assert raises(lambda: M.prepare(bad))
    bad_neg = pd.DataFrame({"id": ["a", "b"], "group": ["White"] * 2, "age": [-1, 30], "pred_age": [4, 25]})
    assert raises(lambda: M.prepare(bad_neg))
    bad_age_nan = pd.DataFrame({"id": ["a", "b"], "group": ["White"] * 2, "age": [np.nan, 30], "pred_age": [4, 25]})
    assert raises(lambda: M.prepare(bad_age_nan))
    assert raises(lambda: M.holm({"x": 0.01, "y": float("nan")}))
    # empty Black 10-17 stratum -> NaN bootstrap replicates -> paired_vs_A must raise, not report p ~ 0
    df_empty = M.prepare(M.frame(["a", "b", "c", "d"], ["White", "White", "Black", "Black"],
                                 [5, 15, 5, 30], [5, 15, 5, 30]))
    plan_e = M.BootPlan(df_empty, B=20, seed=7)
    rep_e = M.model_report(df_empty, plan_e)
    assert rep_e["bootstrap"]["seed"] == 7
    assert raises(lambda: M.paired_vs_A(df_empty, df_empty, plan_e))
    # verdict / a_self_check tolerate None bounds without TypeError
    assert M.a_self_check(rep_e)["gap_ci_contains_0"] is False
    v_none = M.verdict(rep_e, rep_e, {"mae_increase_M_minus_A": {"est": 0.0, "ci": [None, None]}}, 0.01)
    assert v_none["outcome"] == "neither"
    good = {"mae": 4.0, "feasible": True, "n_violations": 0, "fpr_excess": 0, "tpr_excess": 0,
            "mae_excess": 0, "worst_group_tpr": 0.5}
    for rule in ("mae", "worst_group_v3"):
        assert _rank_key({**good, "mae": float("nan")}, rule) > _rank_key(good, rule)
    assert _rank_key({**good, "worst_group_tpr": float("nan")}, "worst_group_v3") > _rank_key(good, "worst_group_v3")
    # missing stratum in selection_stats_v3 must be infeasible, not excess == 0
    ref = {"fpr": {g: 0.01 for g in C.TESTED_GROUPS}, "tpr": {g: 0.8 for g in C.TESTED_GROUPS}, "mae": 4.0}
    st_miss = selection_stats_v3(np.array([5.0, 25.0]), np.array([5.0, 25.0]), np.array(["White", "White"]), ref)
    assert not st_miss["feasible"] and st_miss["n_violations"] > 0
    # invalid method / loss / adv_target raise ValueError
    X_tiny = np.ones((8, 4), np.float32)
    y_tiny = np.arange(8, dtype=float)
    assert raises(lambda: fit_head(X_tiny, y_tiny, {**FIXED_A, "hidden": 0, "lr": 1e-3, "weight_decay": 0, "method": "typo"}, 1, 0, "cpu"))
    assert raises(lambda: fit_head(X_tiny, y_tiny, {**FIXED_A, "hidden": 0, "lr": 1e-3, "weight_decay": 0, "loss": "huber"}, 1, 0, "cpu"))
    assert raises(lambda: fit_head(X_tiny, y_tiny, {**FIXED_A, "hidden": 4, "lr": 1e-3, "weight_decay": 0, "adv_target": "bad"}, 1, 0, "cpu"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
