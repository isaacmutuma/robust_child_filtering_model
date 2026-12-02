"""Diagnostics after the independent review: age-matched teen metrics, ROC / threshold
analysis, and a FairFace label check. Plan and reading rules: docs/FOLLOWUP_DIAGNOSTICS.md.

  CRF_ENV=colab python scripts/followup_diagnostics.py --device cuda [--models A,B,C,C2,E_inv,LEACE_band]

Inputs (Drive): UTKFace + FairFace train embeddings (sha = committed manifests), fold file
(rebuilt, sha = committed), OOF CSVs per_image/oof__<model>__seed0.csv (sha = the model's JSON).
Output: results/followups/diagnostics.json (aggregate only).
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from _common import REPO, sha256
from configs import config as C
from src.folds import make_folds
from src.provenance import write_result
from src.train import FIXED_A, FIXED_E, Standardiser, fit_head

GROUPS = ["White", "Black", "Asian", "Indian"]
FF_GROUPS = {"White": "White", "Black": "Black", "East Asian": "Asian", "Indian": "Indian"}
B_BOOT = 2000


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


# ── 1. age-matched teen metrics ─────────────────────────────────────────────
def age_matched(pred, age, grp, years=range(10, 18), seed=0):
    """Per-year TPR and signed error, standardised to the pooled W+B year mix; W-B with CI."""
    rng = np.random.default_rng(seed)
    wb = np.isin(grp, ["White", "Black"]) & np.isin(age, list(years))
    w = np.array([np.sum(wb & (age == a)) for a in years], float)
    w /= w.sum()
    cells = {(g, a): np.flatnonzero((grp == g) & (age == a)) for g in GROUPS for a in years}
    flag, err = (pred < C.CHILD_AGE_THRESHOLD).astype(float), pred - age

    def stat(draw):
        out = {}
        for g in GROUPS:
            t, e, ok = [], [], True
            for a in years:
                idx = cells[(g, a)]
                if len(idx) == 0:
                    ok = False
                    break
                j = idx[draw(len(idx))]
                t.append(flag[j].mean())
                e.append(err[j].mean())
            out[g] = (float(np.dot(w, t)), float(np.dot(w, e))) if ok else (np.nan, np.nan)
        return out

    pt = stat(lambda n: np.arange(n))
    reps = [stat(lambda n: rng.integers(0, n, n)) for _ in range(B_BOOT)]
    teen = np.isin(age, list(years))
    raw = {g: (float(flag[(grp == g) & teen].mean()), float(err[(grp == g) & teen].mean()))
           for g in GROUPS}
    res = {"year_weights": dict(zip(map(int, years), map(float, w))),
           "matched": {g: {"tpr": pt[g][0], "err": pt[g][1]} for g in GROUPS},
           "raw": {g: {"tpr": raw[g][0], "err": raw[g][1]} for g in GROUPS},
           "n_teen": {g: int(((grp == g) & teen).sum()) for g in GROUPS}}
    for k, i, sign in [("tpr_gap_W_minus_B", 0, 1), ("err_gap_B_minus_W", 1, -1)]:
        d = np.array([sign * (r["White"][i] - r["Black"][i]) for r in reps])
        m = sign * (pt["White"][i] - pt["Black"][i])
        rw = sign * (raw["White"][i] - raw["Black"][i])
        res[k] = {"matched": float(m), "matched_ci": ci(d), "raw": float(rw),
                  "share_remaining": float(m / rw) if rw != 0 else None}
    return res


# ── 2. ROC / threshold ──────────────────────────────────────────────────────
def auc(pos, neg):
    """P(score_pos > score_neg) with score = -pred (younger = child); ties count 1/2."""
    s = np.concatenate([-pos, -neg])
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_threshold(pred, age, grp, seed=0):
    rng = np.random.default_rng(seed)
    out = {"auc": {}}
    for name, (plo, phi, nlo, nhi) in {"minor_vs_adult": (0, 17, 20, 59),
                                       "boundary_15_17_vs_18_21": (15, 17, 18, 21)}.items():
        per, reps = {}, {}
        for g in GROUPS:
            pos = pred[(grp == g) & (age >= plo) & (age <= phi)]
            neg = pred[(grp == g) & (age >= nlo) & (age <= nhi)]
            per[g] = {"auc": auc(pos, neg), "n_pos": int(len(pos)), "n_neg": int(len(neg))}
            reps[g] = np.array([auc(pos[rng.integers(0, len(pos), len(pos))],
                                    neg[rng.integers(0, len(neg), len(neg))])
                                for _ in range(B_BOOT // 4)])   # 500 draws: AUC is slower
            per[g]["ci"] = ci(reps[g])
        d = reps["White"] - reps["Black"]
        out["auc"][name] = {"by_group": per,
                            "W_minus_B": {"est": per["White"]["auc"] - per["Black"]["auc"],
                                          "ci": ci(d)}}
    teen = (age >= 10) & (age <= 17)
    adult, a1819 = (age >= 20) & (age <= 59), (age >= 18) & (age <= 19)
    tpr_w = float((pred[(grp == "White") & teen] < 18).mean())
    bt = np.sort(pred[(grp == "Black") & teen])
    # smallest threshold t with share(pred_B < t) >= tpr_w
    k = int(np.ceil(tpr_w * len(bt)))
    t_b = float(bt[k - 1] + 1e-6) if k > 0 else 18.0
    t_b = max(t_b, 18.0)
    fpr = lambda m, t: float((pred[m] < t).mean()) if m.any() else None
    out["black_only_threshold"] = {
        "white_teen_tpr_at_18": tpr_w, "threshold": t_b, "offset_years": t_b - 18.0,
        "black_teen_tpr_at_18": fpr((grp == "Black") & teen, 18.0),
        "black_adult_fpr_at_18": fpr((grp == "Black") & adult, 18.0),
        "black_adult_fpr_at_t": fpr((grp == "Black") & adult, t_b),
        "black_18_19_fpr_at_18": fpr((grp == "Black") & a1819, 18.0),
        "black_18_19_fpr_at_t": fpr((grp == "Black") & a1819, t_b)}
    out["global_threshold"] = {
        "threshold": t_b,
        "adult_fpr_at_t": {g: fpr((grp == g) & adult, t_b) for g in GROUPS},
        "adult_18_19_fpr_at_t": {g: fpr((grp == g) & a1819, t_b) for g in GROUPS},
        "teen_tpr_at_t": {g: fpr((grp == g) & teen, t_b) for g in GROUPS}}
    return out


# ── 3. FairFace label check ─────────────────────────────────────────────────
def refit_fold_models(X, y, groups, folds, rec, fixed, device):
    """Each fold's refit as in oof_predictions (setting, epochs, seed C.SEED + 1000k)."""
    fns = []
    for f in sorted(rec, key=lambda r: r["test_fold"]):
        k = f["test_fold"]
        tr = folds != k
        st = Standardiser().fit(X[tr])
        s = {**fixed, **f["chosen"]}
        fn, _, _ = fit_head(st(X[tr]), y[tr], s, f["epochs"], C.SEED + 1000 * k, device,
                            None, groups[tr], y[tr])
        fns.append((k, st, fn))
    return fns


def ff_check(pred, bins, ffgrp, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for b in ["3-9", "10-19", "20-29", "30-39"]:
        row = {}
        for g in FF_GROUPS:
            m = (bins == b) & (ffgrp == g)
            row[g] = {"n": int(m.sum()), "mean_pred": float(pred[m].mean()),
                      "share_under_18": float((pred[m] < 18).mean())}
        pb, pw = pred[(bins == b) & (ffgrp == "Black")], pred[(bins == b) & (ffgrp == "White")]
        dm = [pb[rng.integers(0, len(pb), len(pb))].mean() - pw[rng.integers(0, len(pw), len(pw))].mean()
              for _ in range(B_BOOT)]
        ds = [(pb[rng.integers(0, len(pb), len(pb))] < 18).mean()
              - (pw[rng.integers(0, len(pw), len(pw))] < 18).mean() for _ in range(B_BOOT)]
        out[b] = {"by_group": row,
                  "B_minus_W_mean_pred": {"est": float(pb.mean() - pw.mean()), "ci": ci(dm)},
                  "B_minus_W_share_under_18": {"est": float((pb < 18).mean() - (pw < 18).mean()),
                                               "ci": ci(ds)}}
    return out


def main():
    import pandas as pd
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", default="A,B,C,C2,E_inv,LEACE_band")
    ap.add_argument("--oof-dir", default=str(Path(C.DRIVE_ROOT) / "per_image"))
    a = ap.parse_args()
    t0 = time.time()
    ed = Path(C.EMB_DIR)
    for ds in ("utkface", "fairface_train"):
        man = json.loads((REPO / "results/embeddings" / f"{ds}__{C.EMB_TAG}.json").read_text())
        assert sha256(ed / f"{ds}__{C.EMB_TAG}.npz") == man["npz"]["sha256"], ds
    zu = np.load(ed / f"utkface__{C.EMB_TAG}.npz")
    o = np.argsort(zu["ids"])
    ids, X = zu["ids"][o], zu["emb"][o].astype(np.float32)
    age, grp = zu["age"][o].astype(float), zu["group"][o]
    fmap = make_folds(ids.tolist(), grp.tolist(), age.tolist())
    df = pd.DataFrame({"id": sorted(fmap), "fold": [fmap[i] for i in sorted(fmap)]})
    tmp = REPO / "data" / "folds_check.csv"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp, index=False)
    want = json.loads((REPO / "results/folds/utkface_folds_seed0.json").read_text())
    assert sha256(tmp) == want["fold_file"]["sha256"], "fold file differs"
    folds = np.array([fmap[i] for i in ids])

    jsons = {"A": "models/A.json", "B": "models/B.json", "C": "models/C.json",
             "C2": "models/C2.json", "E_inv": "models/E_inv.json",
             "LEACE_band": "followups/LEACE.json"}
    out = {"models": {}}
    for m in a.models.split(","):
        p = Path(a.oof_dir) / f"oof__{m}__seed0.csv"
        man = json.loads((REPO / "results" / jsons[m]).read_text())
        want_sha = (man.get("oof_file") or {}).get("sha256")
        if want_sha is None and m.startswith("LEACE"):
            want_sha = ((man.get("variants", {}).get(m.split("_", 1)[1], {})
                         .get("oof_file") or {}).get("sha256"))
        got = sha256(p)
        assert got == want_sha, f"{m}: OOF file {p} does not match its results JSON ({want_sha})"
        d = pd.read_csv(p, dtype={"id": str}).set_index("id")
        assert len(d) == len(ids) and set(d.index) == set(ids), f"{m}: OOF ids mismatch"
        pred = d.loc[ids, "pred_age"].to_numpy(float)
        print(m, "oof sha OK", flush=True)
        out["models"][m] = {"oof_sha256": got, "oof_sha_matches_json": got == want_sha,
                            "age_matched": age_matched(pred, age, grp),
                            "roc_threshold": roc_threshold(pred, age, grp)}
        am = out["models"][m]["age_matched"]
        print(f"  err gap raw {am['err_gap_B_minus_W']['raw']:+.2f} matched "
              f"{am['err_gap_B_minus_W']['matched']:+.2f} {am['err_gap_B_minus_W']['matched_ci']}; "
              f"teen TPR gap raw {am['tpr_gap_W_minus_B']['raw']:.3f} matched "
              f"{am['tpr_gap_W_minus_B']['matched']:.3f}", flush=True)
        rt = out["models"][m]["roc_threshold"]
        print(f"  boundary AUC W-B {rt['auc']['boundary_15_17_vs_18_21']['W_minus_B']}; "
              f"black-only offset {rt['black_only_threshold']['offset_years']:+.2f} yr, "
              f"Black adult FPR {rt['black_only_threshold']['black_adult_fpr_at_t']:.3f}", flush=True)

    # FairFace label check with A and E as evaluated
    zf = np.load(ed / f"fairface_train__{C.EMB_TAG}.npz")
    Xff, bins, ffgrp = zf["emb"].astype(np.float32), zf["age_bin"], zf["group"]
    out["fairface_label_check"] = {"n": int(len(Xff)), "bin_counts": {
        g: dict(Counter(bins[ffgrp == g])) for g in FF_GROUPS}}
    for m, fixed in [("A", FIXED_A), ("E_inv", FIXED_E)]:
        man = json.loads((REPO / "results" / jsons[m]).read_text())
        fns = refit_fold_models(X, age, grp, folds, man["folds"], fixed, a.device)
        rebuilt = np.full(len(age), np.nan)
        for k, st, fn in fns:
            rebuilt[folds == k] = fn(st(X[folds == k]))
        committed = pd.read_csv(Path(a.oof_dir) / f"oof__{m}__seed0.csv", dtype={"id": str}).set_index("id").loc[ids]
        diff = float(np.max(np.abs(rebuilt - committed["pred_age"].to_numpy(float))))
        pff = np.mean([fn(st(Xff)) for _, st, fn in fns], axis=0)
        out["fairface_label_check"][m] = {"rebuild_max_abs_diff_vs_committed_oof": diff,
                                          "by_bin": ff_check(pff, bins, ffgrp)}
        r = out["fairface_label_check"][m]["by_bin"]
        print(f"FairFace {m} (rebuild diff {diff:.3f} yr): " + "; ".join(
            f"{b}: B-W mean {r[b]['B_minus_W_mean_pred']['est']:+.2f} "
            f"{[round(x, 2) for x in r[b]['B_minus_W_mean_pred']['ci']]}, <18 "
            f"{r[b]['B_minus_W_share_under_18']['est']:+.3f}" for b in r), flush=True)

    out.update({"plan": "docs/FOLLOWUP_DIAGNOSTICS.md", "device": a.device,
                "torch": torch.__version__, "bootstrap": B_BOOT,
                "seconds": round(time.time() - t0, 1)})
    res = write_result(REPO / "results" / "followups" / "diagnostics.json", out, C.as_dict(), REPO)
    print("->", res)


if __name__ == "__main__":
    main()
