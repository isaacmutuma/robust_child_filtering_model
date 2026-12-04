"""Follow-up 5 robustness: seeds, threshold-matched control, paired Black AUC difference.

Plan and reading rules: docs/FOLLOWUP5_ROBUSTNESS.md.
  python scripts/followup5_robustness.py --seeds 0,1,2
Output: results/followups/boundary_loss_robustness.json (aggregate only).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from _common import REPO, sha256
from configs import config as C
from src import metrics as M
from src.folds import make_folds
from src.provenance import write_result
from src.train import FIXED_A, GRID_A, oof_predictions

import followup_boundary_loss as F5


def matched_cutoff(pA, pM, ages):
    """Global cutoff c so A flags the same share of all 18-21-year-olds as M does at 18 (race-free)."""
    m = (ages >= 18) & (ages <= 21)
    share = float((pM[m] < C.CHILD_AGE_THRESHOLD).mean())
    return float(np.quantile(pA[m], share)), share


def paired_auc_diff(pA, pM, ages, groups, g="Black", B=2000, seed=0):
    pos = np.where((groups == g) & (ages >= 15) & (ages <= 17))[0]
    neg = np.where((groups == g) & (ages >= 18) & (ages <= 21))[0]
    est = F5._auc(pM[pos], pM[neg]) - F5._auc(pA[pos], pA[neg])
    rng, bs = np.random.default_rng(seed), []
    for _ in range(B):
        ip, ineg = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        bs.append(F5._auc(pM[ip], pM[ineg]) - F5._auc(pA[ip], pA[ineg]))
    bs = np.array(bs)
    return {"est": est, "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "p_one_sided": float((1 + (bs <= 0).sum()) / (B + 1))}


def summarise(name, rep, pair=None):
    gr = pair["gap_reduction_A_minus_M"] if pair else None
    return (f"{name}: gap {100*rep['tpr_gap_W_minus_B']['est']:.1f}"
            + (f" red {100*gr['est']:+.1f} [{100*gr['ci'][0]:+.1f}, {100*gr['ci'][1]:+.1f}]" if gr else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/local/utkface_cache")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--preds-dir", required=True, help="per-image OOF preds (outside the repo)")
    a = ap.parse_args()

    dd, out_path = Path(a.data_dir), REPO / "results/followups/boundary_loss_robustness.json"
    emb_p, fld_p = dd / f"utkface__{C.EMB_TAG}.npz", dd / "utkface_folds_seed0.csv"
    a_json = json.loads((REPO / "results/models/A.json").read_text())
    assert sha256(emb_p) == a_json["inputs"]["embeddings_sha256"]
    assert sha256(fld_p) == a_json["inputs"]["folds_sha256"]
    zu = np.load(emb_p)
    o = np.argsort(zu["ids"])
    ids, X = zu["ids"][o], zu["emb"][o].astype(np.float32)
    y, groups = zu["age"][o].astype(float), zu["group"][o]
    fmap = make_folds(ids.tolist(), groups.tolist(), y.tolist())
    folds = np.array([fmap[i] for i in ids])
    plan = M.BootPlan(M.prepare(M.frame(ids, groups, y, np.zeros(len(y)))))
    pdir = Path(a.preds_dir)
    pdir.mkdir(parents=True, exist_ok=True)

    specs = {  # identical to followup_boundary_loss.main()
        "D_bnd_plain": ({"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "beta": [0.1, 0.3, 1.0, 3.0]},
                        {"mode": "bnd_plain", "tau": F5.TAU, "k_per_slice": 8}),
        "D_bnd_dro": ({"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "beta": [0.1, 0.3, 1.0, 3.0]},
                      {"mode": "bnd_dro", "tau": F5.TAU, "k_per_slice": 8, "dro_eta": 0.1, "dro_cap": 5.0}),
        "D_cal": ({"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "lam": [1.0, 3.0, 10.0, 30.0]},
                  {"mode": "cal", "k_per_slice": 8}),
    }
    t_all, res = time.time(), {}
    for s in [int(x) for x in a.seeds.split(",")]:
        print(f"\n##### seed {s}", flush=True)
        pf = pdir / f"A_seed{s}.npy"
        if pf.exists():
            pA = np.load(pf)
            refA = json.loads((pdir / f"A_seed{s}_ref.json").read_text())
        else:
            pA, recA = oof_predictions(X, y, folds, GRID_A, FIXED_A, a.device, seed=s, groups=groups, select="mae")
            refA = [{"chosen": r["chosen"], "epochs": r["epochs"], "inner_val_mae": r["inner_val_mae"]} for r in recA]
            np.save(pf, pA)
            (pdir / f"A_seed{s}_ref.json").write_text(json.dumps(refA))
        dA = M.prepare(M.frame(ids, groups, y, pA))
        repA = M.model_report(dA, plan)
        print(summarise("A", repA), flush=True)
        res[f"seed{s}"] = {"A_local": {"report": repA, "boundary_diag": F5.boundary_diagnostics(pA, y, groups)}}
        for name, (grid, extra) in specs.items():
            pf = pdir / f"{name}_seed{s}.npy"
            if pf.exists():
                pM = np.load(pf)
            else:
                fixed = {**FIXED_A, "hidden": 512, "max_epochs": a.max_epochs, **extra}
                pM, _ = F5.run_oof_remedy(X, y, groups, folds, grid, fixed, refA, a.device, seed=s)
                np.save(pf, pM)
            dM = M.prepare(M.frame(ids, groups, y, pM))
            repM, pair = M.model_report(dM, plan), M.paired_vs_A(dA, dM, plan)
            c, share = matched_cutoff(pA, pM, y)
            pAc = pA - (c - C.CHILD_AGE_THRESHOLD)  # shift so "< 18" means "< c" on A's scale
            dAc = M.prepare(M.frame(ids, groups, y, pAc))
            repAc, pairC = M.model_report(dAc, plan), M.paired_vs_A(dAc, dM, plan)
            res[f"seed{s}"][name] = {
                "report": repM, "paired_vs_A_local": pair, "boundary_diag": F5.boundary_diagnostics(pM, y, groups),
                "threshold_control": {"cutoff": c, "flag_share_18_21": share, "A_shift_report": repAc,
                                      "paired_vs_A_shift": pairC},
                "black_auc_diff_vs_A": paired_auc_diff(pA, pM, y, groups),
            }
            print(summarise(name, repM, pair), "|", summarise(f"vs A@{c:.2f}", repAc, pairC),
                  "| dAUC_B", round(res[f"seed{s}"][name]["black_auc_diff_vs_A"]["est"], 3), flush=True)
            write_result(out_path, {"plan": "docs/FOLLOWUP5_ROBUSTNESS.md", "device": a.device,
                                    "torch": torch.__version__, "max_epochs": a.max_epochs,
                                    "seeds": res, "seconds_total": round(time.time() - t_all, 1)},
                         C.as_dict(), REPO)
    print("done", round(time.time() - t_all), "s")


if __name__ == "__main__":
    main()
