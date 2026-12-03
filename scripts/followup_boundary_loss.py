"""Follow-up 5 (Exploratory Remedy): Age-18 Boundary Loss + Group DRO on Frozen CLIP
and Race-Free Abstention-Band Analysis.

Plan, Isaac's pre-run prediction, and reading rules: docs/FOLLOWUP_BOUNDARY_LOSS.md.

  python scripts/followup_boundary_loss.py --data-dir data/local/utkface_cache --device mps

Conditions (outside the locked Holm family; race labels used ONLY in training loss,
ZERO race labels at test time, single < 18 threshold, guarded by worst_group_v3):
  A_local      Plain L1 baseline rebuilt on the same device (paired reference)
  D_bnd_plain  L1(random batch) + beta * BCE_at_18(stratified 10-17 vs 18-25 aux batch)
  D_bnd_dro    L1(random batch) + beta * GroupDRO_BCE_at_18(aux batch) [Isaac's primary bet]
  D_cal        L1(random batch) + lam * one-sided teen over-estimation + young-adult guard

Output: results/followups/boundary_loss.json (aggregate only; no per-image predictions committed).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from _common import REPO, sha256
from configs import config as C
from src import metrics as M
from src.folds import make_folds
from src.provenance import write_result
from src.train import (FIXED_A, GRID_A, Standardiser, _make_head, _rank_key,
                       _reference_A, fit_head, group_fpr_mae, group_tpr,
                       grid_settings, oof_predictions, predict,
                       selection_stats_v3)

TAU = 2.0   # boundary sigmoid temperature in years: p(child) = sigmoid((18 - pred) / TAU)


def _auc(pos, neg):
    """P(score_pos > score_neg) with score = -pred (younger = child); ties = 0.5."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([-pos, -neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def boundary_diagnostics(pred, ages, groups, seed=0, B=1000):
    """Boundary ranking AUC (15-17 vs 18-21), 18-19 FPR, and age-matched 10-17 teen gap."""
    pred, ages, groups = np.asarray(pred, float), np.asarray(ages, float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    out = {"auc_15_17_vs_18_21": {}, "fpr_18_19": {}}
    for g in C.TESTED_GROUPS:
        pos = pred[(groups == g) & (ages >= 15) & (ages <= 17)]
        neg = pred[(groups == g) & (ages >= 18) & (ages <= 21)]
        a_est = _auc(pos, neg)
        if len(pos) and len(neg):
            boots = [_auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(B)]
            a_ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        else:
            a_ci = [float("nan"), float("nan")]
        out["auc_15_17_vs_18_21"][g] = {"est": a_est, "ci": a_ci, "n_pos": int(len(pos)), "n_neg": int(len(neg))}
        m18 = (groups == g) & (ages >= 18) & (ages <= 19)
        out["fpr_18_19"][g] = {"est": float((pred[m18] < C.CHILD_AGE_THRESHOLD).mean()) if m18.any() else float("nan"),
                               "n": int(m18.sum())}
    # Age-matched 10-17 teen TPR gap & signed error gap (pooled W+B year weights)
    years = list(range(10, 18))
    wb = np.isin(groups, ["White", "Black"]) & np.isin(ages, years)
    w = np.array([np.sum(wb & (ages == a)) for a in years], float)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(years)) / len(years)
    matched_tpr, matched_err = {}, {}
    for g in ("White", "Black"):
        t_yr, e_yr = [], []
        for a in years:
            m = (groups == g) & (ages == a)
            t_yr.append(float((pred[m] < C.CHILD_AGE_THRESHOLD).mean()) if m.any() else float("nan"))
            e_yr.append(float((pred[m] - ages[m]).mean()) if m.any() else float("nan"))
        matched_tpr[g] = float(np.dot(w, t_yr))
        matched_err[g] = float(np.dot(w, e_yr))
    out["age_matched_teen"] = {
        "tpr_White": matched_tpr["White"], "tpr_Black": matched_tpr["Black"],
        "tpr_gap_W_minus_B": matched_tpr["White"] - matched_tpr["Black"],
        "err_gap_B_minus_W": matched_err["Black"] - matched_err["White"],
    }
    return out


def abstention_band_analysis(pred, ages, groups, cutoffs=(18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0)):
    """Race-free two-stage abstention / conservative-filter band:
    pred < 18 -> auto-child; 18 <= pred <= t_hi -> deferred/uncertain; pred > t_hi -> auto-adult.
    Zero race labels used at inference."""
    pred, ages, groups = np.asarray(pred, float), np.asarray(ages, float), np.asarray(groups)
    rows = []
    bt = (groups == "Black") & (ages >= 10) & (ages <= 17)
    wt = (groups == "White") & (ages >= 10) & (ages <= 17)
    b18 = (groups == "Black") & (ages >= 18) & (ages <= 19)
    w18 = (groups == "White") & (ages >= 18) & (ages <= 19)
    ba = (groups == "Black") & (ages >= 20) & (ages <= 59)
    wa = (groups == "White") & (ages >= 20) & (ages <= 59)
    for t_hi in cutoffs:
        deferred = (pred >= C.CHILD_AGE_THRESHOLD) & (pred <= t_hi)
        flagged_or_def = pred <= t_hi
        b_rec = float(flagged_or_def[bt].mean()) if bt.any() else float("nan")
        w_rec = float(flagged_or_def[wt].mean()) if wt.any() else float("nan")
        rows.append({
            "t_hi": float(t_hi),
            "pct_all_deferred": round(100.0 * float(deferred.mean()), 2),
            "pct_black_teens_caught_or_deferred": round(100.0 * b_rec, 1),
            "pct_white_teens_caught_or_deferred": round(100.0 * w_rec, 1),
            "teen_gap_W_minus_B_pts": round(100.0 * (w_rec - b_rec), 1),
            "pct_black_teens_missed_auto_adult": round(100.0 * (1.0 - b_rec), 1),
            "black_18_19_in_child_or_deferred_pct": round(100.0 * float(flagged_or_def[b18].mean()), 1) if b18.any() else None,
            "white_18_19_in_child_or_deferred_pct": round(100.0 * float(flagged_or_def[w18].mean()), 1) if w18.any() else None,
            "black_adult_20_59_in_child_or_deferred_pct": round(100.0 * float(flagged_or_def[ba].mean()), 2) if ba.any() else None,
            "white_adult_20_59_in_child_or_deferred_pct": round(100.0 * float(flagged_or_def[wa].mean()), 2) if wa.any() else None,
        })
    return rows


def fit_boundary_head(Xtr, ytr, gtr, s, epochs, seed, device, Xval=None):
    """Train MLP age head with decoupled main L1 (random batch) + auxiliary boundary/calibration
    loss on a stratified (10-17 teen vs 18-25 young-adult) per-race batch.

    When beta == 0 and lam == 0, uses the exact same RNG sequence as src.train.fit_head.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    y_mu, y_sd = float(ytr.mean()), float(ytr.std()) or 1.0
    model = _make_head(Xtr.shape[1], s["hidden"], s["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    loss_l1 = nn.L1Loss()
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    X = torch.from_numpy(Xtr).to(device)
    y_std = torch.from_numpy(((ytr - y_mu) / y_sd).astype(np.float32)).to(device)
    y_raw = torch.from_numpy(ytr.astype(np.float32)).to(device)
    Xv = torch.from_numpy(Xval).to(device) if Xval is not None else None

    mode = s["mode"]  # "bnd_plain", "bnd_dro", "cal"
    beta = float(s.get("beta", 0.0))
    lam = float(s.get("lam", 0.0))
    tau = float(s.get("tau", TAU))
    k_per_slice = int(s.get("k_per_slice", 16))
    active = (beta > 0.0) or (lam > 0.0)

    # Pre-index per-race boundary pools strictly inside Xtr (no val/test leakage)
    rng_aux = np.random.default_rng(seed + 4242)
    gtr_arr = np.asarray(gtr)
    races = sorted(set(gtr_arr.tolist()))
    teen_pools, ya_pools = [], []
    for r in races:
        tp = np.flatnonzero((gtr_arr == r) & (ytr >= 10) & (ytr <= 17))
        yp = np.flatnonzero((gtr_arr == r) & (ytr >= 18) & (ytr <= 25))
        if len(tp) > 0 and len(yp) > 0:
            teen_pools.append(tp)
            ya_pools.append(yp)
    n_races_act = len(teen_pools)
    n_slices = 2 * n_races_act
    if mode == "bnd_dro" and n_slices > 0:
        dro_eta = float(s.get("dro_eta", 0.1))
        dro_cap = float(s.get("dro_cap", 5.0)) / n_slices   # max weight <= 5x uniform
        q = np.full(n_slices, 1.0 / n_slices, dtype=np.float64)
    else:
        q = None

    def _sample_aux():
        idxs = []
        for tp in teen_pools:
            idxs.append(rng_aux.choice(tp, size=k_per_slice, replace=True))
        for yp in ya_pools:
            idxs.append(rng_aux.choice(yp, size=k_per_slice, replace=True))
        return torch.from_numpy(np.concatenate(idxs)).to(device)

    val_preds = [] if Xv is not None else None
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(X), generator=gen).split(s["batch_size"]):
            b = b.to(device)
            opt.zero_grad()
            out_main = model(X[b]).squeeze(1)
            loss = loss_l1(out_main, y_std[b])

            if active and n_races_act > 0:
                aux_idx = _sample_aux()
                out_aux = model(X[aux_idx]).squeeze(1)
                pred_yr = out_aux * y_sd + y_mu
                true_yr = y_raw[aux_idx]

                if mode in ("bnd_plain", "bnd_dro"):
                    logits = (C.CHILD_AGE_THRESHOLD - pred_yr) / tau
                    targets = (true_yr < C.CHILD_AGE_THRESHOLD).float()
                    per_ex = bce_none(logits, targets).view(n_slices, k_per_slice).mean(dim=1)
                    if mode == "bnd_plain":
                        aux_loss = per_ex.mean()
                    else:
                        with torch.no_grad():
                            lv = per_ex.detach().cpu().numpy().astype(np.float64)
                            q_new = q * np.exp(dro_eta * np.clip(lv, 0.0, 10.0))
                            q_new = q_new / q_new.sum()
                            # iterative cap projection so sum(q) == 1 and max(q) <= dro_cap
                            for _ in range(10):
                                over = q_new > dro_cap
                                if not over.any():
                                    break
                                rem = 1.0 - dro_cap * over.sum()
                                q_new[over] = dro_cap
                                q_new[~over] *= rem / max(q_new[~over].sum(), 1e-12)
                            q = q_new
                        qw = torch.as_tensor(q, dtype=per_ex.dtype, device=device)
                        aux_loss = (qw * per_ex).sum()
                    loss = loss + beta * aux_loss
                elif mode == "cal":
                    # First n_races_act slices = teens (10-17); next n_races_act = young adults (18-25)
                    pred_slices = pred_yr.view(n_slices, k_per_slice)
                    true_slices = true_yr.view(n_slices, k_per_slice)
                    teen_err = (pred_slices[:n_races_act] - true_slices[:n_races_act]).mean(dim=1)
                    over_pen = torch.relu(teen_err).pow(2).mean()
                    ya_under = torch.relu(C.CHILD_AGE_THRESHOLD - pred_slices[n_races_act:]).mean(dim=1)
                    fp_pen = ya_under.pow(2).mean()
                    loss = loss + lam * (over_pen + fp_pen) / (y_sd * y_sd)
                else:
                    raise ValueError(f"unknown mode: {mode!r}")

            loss.backward()
            opt.step()

        if Xv is not None:
            val_preds.append(predict(model, Xv) * y_sd + y_mu)

    def predict_fn(Xn):
        return predict(model, torch.from_numpy(Xn).to(device)) * y_sd + y_mu

    info = {"final_dro_weights": None if q is None else [round(float(x), 4) for x in q]}
    return predict_fn, (np.stack(val_preds) if val_preds is not None else None), info


def run_oof_remedy(X, y, groups, folds, grid, fixed, ref_A, device, seed=C.SEED, log=print):
    """5-fold CV tuned strictly on inner fold (k+1)%5 via worst_group_v3, refit on 4 folds."""
    K = int(folds.max()) + 1
    pred, recs = np.full(len(y), np.nan), []
    for k in range(K):
        t0, v = time.time(), (k + 1) % K
        tr_in, va, tr_all, te = (folds != k) & (folds != v), folds == v, folds != k, folds == k
        st_in = Standardiser().fit(X[tr_in])
        ref = _reference_A(ref_A[k], X, y, groups, tr_in, va, st_in, seed, k, device)
        trials = []
        for i, gs in enumerate(grid_settings(grid)):
            s = {**fixed, **gs}
            _, vp, _ = fit_boundary_head(st_in(X[tr_in]), y[tr_in], groups[tr_in], s, s["max_epochs"],
                                         seed + 1000 * k + i, device, st_in(X[va]))
            stats = [selection_stats_v3(p, y[va], groups[va], ref) for p in vp]
            best = min(range(len(stats)), key=lambda e: _rank_key(stats[e], "worst_group_v3"))
            trials.append({"setting": gs, "best_epoch": best + 1, "val_mae": stats[best]["mae"],
                           "val_worst_group_tpr": stats[best]["worst_group_tpr"],
                           "val_feasible": stats[best]["feasible"],
                           "_key": _rank_key(stats[best], "worst_group_v3")})
        win = min(trials, key=lambda t: t["_key"])
        s = {**fixed, **win["setting"]}
        st_all = Standardiser().fit(X[tr_all])
        pfn, _, info = fit_boundary_head(st_all(X[tr_all]), y[tr_all], groups[tr_all], s,
                                         win["best_epoch"], seed + 1000 * k, device)
        pred[te] = pfn(st_all(X[te]))
        rec = {"test_fold": k, "chosen": win["setting"], "epochs": win["best_epoch"],
               "inner_val_mae": win["val_mae"], "inner_val_worst_group_tpr": win["val_worst_group_tpr"],
               "inner_val_feasible": win["val_feasible"],
               "test_mae": float(np.abs(pred[te] - y[te]).mean()),
               "refit_info": info, "seconds": round(time.time() - t0, 1)}
        recs.append(rec)
        log(f"  fold {k}: {win['setting']} x {win['best_epoch']} ep | val_wg={win['val_worst_group_tpr']:.3f} "
            f"(feas={win['val_feasible']}) | test MAE={rec['test_mae']:.2f} ({rec['seconds']:.1f}s)")
    return pred, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/local/utkface_cache")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--resume", action="store_true",
                    help="Skip D_* conditions already saved in results/followups/boundary_loss.json")
    a = ap.parse_args()

    t_all = time.time()
    dd = Path(a.data_dir)
    emb_p = dd / f"utkface__{C.EMB_TAG}.npz"
    fld_p = dd / "utkface_folds_seed0.csv"
    out_path = REPO / "results" / "followups" / "boundary_loss.json"
    a_json = json.loads((REPO / "results/models/A.json").read_text())
    emb_sha, fld_sha = sha256(emb_p), sha256(fld_p)
    assert emb_sha == a_json["inputs"]["embeddings_sha256"], "embeddings sha mismatch"
    assert fld_sha == a_json["inputs"]["folds_sha256"], "folds sha mismatch"

    zu = np.load(emb_p)
    order = np.argsort(zu["ids"])
    ids, X = zu["ids"][order], zu["emb"][order].astype(np.float32)
    y, groups = zu["age"][order].astype(float), zu["group"][order]
    fmap = make_folds(ids.tolist(), groups.tolist(), y.tolist())
    folds = np.array([fmap[i] for i in ids])

    print(f"Loaded {len(ids)} UTKFace embeddings on device={a.device} (torch {torch.__version__})", flush=True)
    plan = M.BootPlan(M.prepare(M.frame(ids, groups, y, np.zeros(len(y)))))

    saved_conditions = {}
    if a.resume and out_path.exists():
        prev = json.loads(out_path.read_text())
        same = (prev.get("inputs", {}).get("utkface_npz_sha256") == emb_sha
                and prev.get("inputs", {}).get("folds_sha256") == fld_sha
                and prev.get("device") == a.device
                and prev.get("max_epochs") == a.max_epochs)
        if same:
            saved_conditions = dict(prev.get("conditions", {}))
            print(f"Resuming from {out_path} with completed conditions: {list(saved_conditions)}", flush=True)
        else:
            print("Existing checkpoint settings differ; starting fresh.", flush=True)

    def _save(conds, complete=False):
        payload = {
            "followup": "5: Age-18 boundary loss + Group DRO on frozen CLIP & abstention-band analysis",
            "plan": "docs/FOLLOWUP_BOUNDARY_LOSS.md",
            "inputs": {"utkface_npz_sha256": emb_sha, "folds_sha256": fld_sha},
            "device": a.device, "torch": torch.__version__, "max_epochs": a.max_epochs,
            "complete": complete,
            "conditions": conds, "seconds_total": round(time.time() - t_all, 1),
        }
        return write_result(out_path, payload, C.as_dict(), REPO)

    # 1. Rebuild A_local on the exact same device so paired tests have zero device-drift confound
    print("\n=== A_local (same-device baseline) ===", flush=True)
    pA, recA = oof_predictions(X, y, folds, GRID_A, FIXED_A, a.device, groups=groups, select="mae")
    refA = [{"chosen": r["chosen"], "epochs": r["epochs"], "inner_val_mae": r["inner_val_mae"]} for r in recA]
    dA = M.prepare(M.frame(ids, groups, y, pA))
    repA = M.model_report(dA, plan)
    diagA = boundary_diagnostics(pA, y, groups)
    print(f"A_local: gap={100*repA['tpr_gap_W_minus_B']['est']:.1f} pts | "
          f"B_teen={repA['by_group']['Black']['tpr_teen']['est']:.3f} "
          f"W_teen={repA['by_group']['White']['tpr_teen']['est']:.3f} | "
          f"B_AUC={diagA['auc_15_17_vs_18_21']['Black']['est']:.3f} "
          f"W_AUC={diagA['auc_15_17_vs_18_21']['White']['est']:.3f} | "
          f"B18_19_FPR={diagA['fpr_18_19']['Black']['est']:.3f} | MAE={repA['mae_overall']['est']:.2f}", flush=True)

    conditions = {
        **saved_conditions,
        "A_local": {"report": repA, "boundary_diag": diagA, "folds": refA,
                    "abstention_band": abstention_band_analysis(pA, y, groups)},
    }
    _save(conditions, complete=False)

    # 2. Run the 3 Step-1 loss remedies (include weight_decay in grid so v3 can curb small-slice memorization)
    specs = [
        ("D_bnd_plain",
         {"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "beta": [0.1, 0.3, 1.0, 3.0]},
         {**FIXED_A, "hidden": 512, "max_epochs": a.max_epochs,
          "mode": "bnd_plain", "tau": TAU, "k_per_slice": 8}),
        ("D_bnd_dro",
         {"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "beta": [0.1, 0.3, 1.0, 3.0]},
         {**FIXED_A, "hidden": 512, "max_epochs": a.max_epochs,
          "mode": "bnd_dro", "tau": TAU, "k_per_slice": 8, "dro_eta": 0.1, "dro_cap": 5.0}),
        ("D_cal",
         {"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "lam": [1.0, 3.0, 10.0, 30.0]},
         {**FIXED_A, "hidden": 512, "max_epochs": a.max_epochs,
          "mode": "cal", "k_per_slice": 8}),
    ]

    for name, grid, fixed in specs:
        if a.resume and name in saved_conditions:
            print(f"\n=== {name} (loaded from checkpoint) ===", flush=True)
            continue
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        pM, recM = run_oof_remedy(X, y, groups, folds, grid, fixed, refA, a.device)
        dM = M.prepare(M.frame(ids, groups, y, pM))
        repM = M.model_report(dM, plan)
        pairM = M.paired_vs_A(dA, dM, plan)
        diagM = boundary_diagnostics(pM, y, groups)
        gr = pairM["gap_reduction_A_minus_M"]
        print(f"-> {name}: gap={100*repM['tpr_gap_W_minus_B']['est']:.1f} pts "
              f"(red={100*gr['est']:+.1f} [{100*gr['ci'][0]:+.1f}, {100*gr['ci'][1]:+.1f}], p={gr['p_one_sided']:.3f}) | "
              f"B_teen={repM['by_group']['Black']['tpr_teen']['est']:.3f} "
              f"W_teen={repM['by_group']['White']['tpr_teen']['est']:.3f} | "
              f"max_FPR={max(x['fpr_adult']['est'] for x in repM['by_group'].values()):.3f} | "
              f"B18_19_FPR={diagM['fpr_18_19']['Black']['est']:.3f} | "
              f"B_AUC={diagM['auc_15_17_vs_18_21']['Black']['est']:.3f} | "
              f"MAE={repM['mae_overall']['est']:.2f} ({time.time()-t0:.1f}s)", flush=True)
        conditions[name] = {
            "report": repM, "paired_vs_A_local": pairM, "boundary_diag": diagM,
            "folds": recM, "abstention_band": abstention_band_analysis(pM, y, groups),
            "seconds": round(time.time() - t0, 1),
        }
        _save(conditions, complete=False)

    out_p = _save(conditions, complete=True)
    print("\nSaved ->", out_p, f"(total {round(time.time() - t_all, 1):.1f}s)")


if __name__ == "__main__":
    main()
