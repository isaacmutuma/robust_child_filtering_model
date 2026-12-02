"""The submission notebook's code must give the same results as the tested repo code.

  python tests/test_submission_notebook.py
Builds notebooks/submission/DLP_term_project.ipynb, executes its library cells (not the
download / CLIP / experiment cells) on synthetic data and compares with src/.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import build_submission_notebook as B  # noqa: E402
from src import folds as RF  # noqa: E402
from src import leace as RL  # noqa: E402
from src import train as T  # noqa: E402
from test_model_e import synth  # noqa: E402

LIB_MARKERS = ("from types import SimpleNamespace", "def age_band", "STRATA = list", "def fit_predict_probe",
               "# ── Age head", "def _onehot")


def notebook_namespace():
    nb = B.build()
    ns = {}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and any(m in src for m in LIB_MARKERS):
            lib = src.split("\nfold_of =")[0].split("\ndef mlp_probe")[0]   # drop experiment parts
            exec(compile(lib, "<notebook>", "exec"), ns)
    return ns


def test_library_matches_repo():
    ns = notebook_namespace()
    X, y, g = synth(2500, seed=3, race_strength=2.0)
    ids = [f"id{i:05d}" for i in range(len(y))]
    # folds: verbatim copy
    assert ns["make_folds"](ids, list(g), list(y)) == RF.make_folds(ids, list(g), list(y))
    folds = np.arange(len(y)) % 5
    grid = {"hidden": [0, 32], "lr": [3e-3], "weight_decay": [1e-4]}
    fixedA = {**T.FIXED_A, "max_epochs": 4}
    saved = T.GRID_A
    T.GRID_A, ns["GRID_A"] = grid, grid
    try:
        pA_repo, recA = T.oof_predictions(X, y, folds, grid, fixedA, groups=g, log=lambda *_: None)
        pA_nb, recA_nb = ns["oof_predictions"](X, y, folds, grid, fixedA, groups=g, log=lambda *_: None)
        assert np.array_equal(pA_repo, pA_nb), np.abs(pA_repo - pA_nb).max()
        assert [r["chosen"] for r in recA] == [r["chosen"] for r in recA_nb]
        ref = [{"chosen": r["chosen"], "epochs": r["epochs"], "inner_val_mae": r["inner_val_mae"],
                "test_mae": r["test_mae"]} for r in recA]
        gridE = {"hidden": [32], "lr": [3e-3], "weight_decay": [1e-4], "adv_lambda": [0.3, 1.0],
                 "adv_target": ["max_ce", "prior"]}
        fixedE = {**T.FIXED_E, "max_epochs": 4}
        pr_repo, pr_nb = {}, {}
        pE_repo, recE = T.oof_predictions(X, y, folds, gridE, fixedE, groups=g, select="worst_group_v3",
                                          ref_A=ref, probe_out=pr_repo, log=lambda *_: None)
        pE_nb, recE_nb = ns["oof_predictions"](X, y, folds, gridE, fixedE, groups=g, select="worst_group_v3",
                                               ref_A=ref, probe_out=pr_nb, log=lambda *_: None)
        assert np.array_equal(pE_repo, pE_nb), np.abs(pE_repo - pE_nb).max()
        assert [r["chosen"] for r in recE] == [r["chosen"] for r in recE_nb]
        for k in pr_repo:
            assert list(pr_repo[k]) == list(pr_nb[k]), k
        pL_repo, _ = T.oof_predictions(X, y, folds, grid, fixedA, groups=g, log=lambda *_: None,
                                       prep=RL.prep_factory(True))
        pL_nb, _ = ns["oof_predictions"](X, y, folds, grid, fixedA, groups=g, log=lambda *_: None,
                                         prep=ns["prep_factory"](True))
        assert np.array_equal(pL_repo, pL_nb)
        print("  A, E (v3 + probe) and LEACE out-of-fold predictions identical to the repo")
    finally:
        T.GRID_A = saved


def test_notebook_cells_parse_and_style():
    import ast
    nb = B.build()
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code":
            ast.parse("\n".join(l for l in src.split("\n")
                                if not l.lstrip().startswith(("!", "%"))))
    text = json.dumps(nb)
    assert "[202555404] [Isaac Mutuma]" in text and "I predict, because" in text
    assert not any("drive.mount" in "".join(c["source"]) for c in nb["cells"])   # no Drive mount needed after ICCWD removal
    assert "ICCWD" not in text and "select_demo_faces" in text


def test_demo_face_selection_and_run_flags():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nb = B.build()
    # Extract and test select_demo_faces from Section 10
    demo_cell = next("".join(c["source"]) for c in nb["cells"]
                     if c["cell_type"] == "code" and "def select_demo_faces(" in "".join(c["source"]))
    ns_demo = {"np": np}
    exec(compile(demo_cell.split("\nif RUN.get(")[0], "<demo>", "exec"), ns_demo)
    rows = []
    idx = 0
    for grp in ("Black", "White", "Asian"):
        for gen in ("female", "male"):
            for age in [4, 6, 8, 11, 13, 15, 16, 17, 25]:
                for rep in range(2):
                    rows.append({"id": f"u{idx:04d}", "group": grp, "gender": gen, "age": float(age)})
                    idx += 1
    df_syn = pd.DataFrame(rows)
    p1 = ns_demo["select_demo_faces"](df_syn, seed=0)
    p2 = ns_demo["select_demo_faces"](df_syn.sample(frac=1, random_state=42), seed=0)
    assert p1 == p2, "demo draw depends on input order"
    s_df = df_syn.sort_values("id", kind="stable").reset_index(drop=True)
    all_ids = []
    for band, lo, hi, k in [("teens", 10, 17, 6), ("control", 3, 9, 4)]:
        for grp in ("Black", "White"):
            idxs = p1[band][grp]
            assert len(idxs) == k
            sub = s_df.iloc[idxs]
            assert (sub["group"] == grp).all()
            assert ((sub["age"] >= lo) & (sub["age"] <= hi)).all()
            assert (sub["gender"] == "female").sum() == k // 2 and (sub["gender"] == "male").sum() == k // 2
            all_ids.extend(sub["id"].tolist())
    assert len(set(all_ids)) == len(all_ids) == 20
    # Verify Section 6.4 does not crash when RUN['E'] = False (predE absent, RECORDS has only A)
    fig_cell = next("".join(c["source"]) for c in nb["cells"]
                    if c["cell_type"] == "code" and "Minors flagged as children" in "".join(c["source"]))
    ns_fig = {"np": np, "plt": plt, "RECORDS": {"A": []},
              "groups": np.array(["White", "Black"] * 20),
              "ages": np.array([a % 31 for a in range(40)], float),
              "predA": np.array([a % 31 for a in range(40)], float)}
    exec(compile(fig_cell.replace("plt.show()", "plt.close('all')"), "<sec64>", "exec"), ns_fig)
    # Verify notebook TRAIN rank_key rejects NaN MAE like src/train.py
    ns = notebook_namespace()
    good = {"mae": 4.0, "feasible": True, "n_violations": 0, "fpr_excess": 0, "tpr_excess": 0,
            "mae_excess": 0, "worst_group_tpr": 0.5}
    assert ns["rank_key"]({**good, "mae": float("nan")}, "v3") > ns["rank_key"](good, "v3")


def test_professor_controls_and_fold_variability():
    nb = B.build()
    ns = notebook_namespace()
    # 1. Extract and test oof_threshold_controls (Section 6.2b)
    ctrl_cell = next("".join(c["source"]) for c in nb["cells"]
                     if c["cell_type"] == "code" and "def oof_threshold_controls(" in "".join(c["source"]))
    ns_ctrl = {"np": np, "C": ns["C"]}
    exec(compile(ctrl_cell.split("\nif RUN[\"A\"]:")[0], "<sec62b>", "exec"), ns_ctrl)
    oof_threshold_controls = ns_ctrl["oof_threshold_controls"]

    rng = np.random.default_rng(123)
    ages_list, groups_list, folds_list, pred_list = [], [], [], []
    for k in range(5):
        for g in ("White", "Black", "Asian", "Indian", "Others"):
            # minors 0-9, teens 10-17, young adults 18-19, adults 20-59
            a = np.array([2, 5, 8] + list(range(10, 18)) * 3 + [18, 19] * 3 + list(range(20, 60)), dtype=float)
            bias = 4.0 if (g == "Black") else 0.0   # Black faces over-estimated by +4 years
            p = a + bias + rng.normal(0.0, 1.0, size=len(a))
            ages_list.append(a); groups_list.append(np.full(len(a), g))
            folds_list.append(np.full(len(a), k)); pred_list.append(p)
    ages = np.concatenate(ages_list)
    groups = np.concatenate(groups_list)
    folds = np.concatenate(folds_list)
    pred = np.concatenate(pred_list)

    out = oof_threshold_controls(pred, ages, groups, folds)
    p_glob, ts_glob = out["global_safe"]
    p_blk, ts_blk = out["black_matched"]
    assert len(ts_glob) == 5 and all(t >= 18.0 for t in ts_glob)
    assert len(ts_blk) == 5 and all(t > 18.0 for t in ts_blk)
    # black_matched must leave all non-Black predictions bit-identical
    assert np.array_equal(p_blk[groups != "Black"], pred[groups != "Black"])
    # black_matched must increase Black teen TPR
    bt = (groups == "Black") & (ages >= 10) & (ages <= 17)
    assert (p_blk[bt] < 18.0).mean() > (pred[bt] < 18.0).mean()
    # Strict out-of-fold isolation: perturbing fold 0 predictions must NOT change fold 0's chosen cutoffs
    pred_pert = pred.copy()
    pred_pert[folds == 0] += 50.0
    out_pert = oof_threshold_controls(pred_pert, ages, groups, folds)
    assert out_pert["global_safe"][1][0] == ts_glob[0]
    assert out_pert["black_matched"][1][0] == ts_blk[0]

    # 2. Extract and test fold_variability (Section 7.5)
    fv_cell = next("".join(c["source"]) for c in nb["cells"]
                   if c["cell_type"] == "code" and "def fold_variability(" in "".join(c["source"]))
    ns_fv = {"np": np, "C": ns["C"], "selection_stats": ns["selection_stats"]}
    exec(compile(fv_cell.split("\nFOLD_VAR =")[0], "<sec75>", "exec"), ns_fv)
    recs = {"A": [{"test_fold": k, "epochs": 10 + k, "inner_val_mae": 4.2, "train_mae_at_chosen": 3.8}
                  for k in range(5)]}
    fv = ns_fv["fold_variability"]({"A": pred}, ages, groups, folds, recs)
    assert len(fv["A"]["per_fold"]) == 5
    assert fv["A"]["epochs_by_fold"] == [10, 11, 12, 13, 14]
    assert abs(fv["A"]["val_minus_train_mae"] - 0.4) < 1e-9
    assert np.isfinite(fv["A"]["gap_mean"]) and fv["A"]["gap_sd"] >= 0.0
    assert np.isfinite(fv["A"]["black_teen_tpr_mean"]) and fv["A"]["black_teen_tpr_sd"] >= 0.0

    # 3. Verify notebook_F_results.json provenance keys
    assert all(k in fv_cell for k in ('"controls"', '"leakage_probe_E"', '"leakage_probe_F2"',
                                      '"fold_variability"', '"attention"', '"holm"'))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
