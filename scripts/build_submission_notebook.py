"""Build the course submission notebook: notebooks/submission/DLP_term_project.ipynb.

  python scripts/build_submission_notebook.py

The notebook is self-contained: it downloads the pinned data and CLIP weights, computes the
embeddings, builds the folds and trains every condition, so it can be reproduced on Colab
from the notebook alone. Evaluation code (metrics, folds, leakage probe, LEACE) is copied
verbatim from src/ (only the import lines are removed); the training code is a shorter
version of src/train.py that keeps only what the submitted conditions use.
tests/test_submission_notebook.py checks that both give identical results to the repo.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "notebooks" / "submission" / "DLP_term_project.ipynb"
GITHUB_RAW = "https://raw.githubusercontent.com/isaacmutuma/robust_child_filtering_model/main"


def module_code(rel):
    """Source of a repo module without its local imports and module docstring."""
    src = (REPO / rel).read_text()
    src = re.sub(r'^"""[\s\S]*?"""\n', "", src, count=1)
    keep = [l for l in src.split("\n")
            if not re.match(r"^(from (configs|src)[\w.]* import|import (configs|src))", l)]
    return "\n".join(keep).strip() + "\n"


def followup3_code():
    """Library part of scripts/followup_layers.py for the notebook (same functions, notebook names)."""
    src = (REPO / "scripts/followup_layers.py").read_text()
    body = src.split("# ── extraction")[1].split("\ndef extract(")[0]
    rest = src.split("# ── readouts")[1].split("\ndef main(")[0]
    code = "# ── follow-up 3: features at every depth" + body + "\n# ── readouts" + rest
    code = code.replace("M.", "").replace("LK.", "").replace("def evaluate(", "def evaluate_depth(")
    head = src.split("DEPTHS = ")[1].split("\n\n\n")[0]
    return "DEPTHS = " + head + "\n\n\n" + code


LAYER_FIG = r'''# figure: one panel per measure, CLS and mean-patch readouts across depth; F's LoRA blocks shaded;
# grey diamond = linear readout of the final CLIP embedding (with 95% CI)
COL = {"cls": "#257de0", "mean": "#f47230"}
MARK = {"cls": "o", "mean": "s"}
LABEL = {"cls": "CLS token", "mean": "mean patch token"}
panels = [("tpr_gap_W_minus_B", "White − Black TPR gap (minors)"),
          ("age_err_gap_B_minus_W_age_matched", "Black − White age over-estimation,\nage-matched (years)"),
          ("race_probe_bal_acc", "race readable by a linear probe\n(balanced accuracy, chance 0.20)")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
for ax, (key, title) in zip(axes, panels):
    ax.axvspan(19.5, 24.5, color="#000000", alpha=0.06, lw=0)
    for pool in POOLS:
        ls = [l for l in range(DEPTHS) if f"{pool}_{l}" in LAYERS]
        est = np.array([LAYERS[f"{pool}_{l}"][key]["est"] for l in ls])
        ci_ = np.array([LAYERS[f"{pool}_{l}"][key]["ci"] for l in ls], float)
        ax.fill_between(ls, ci_[:, 0], ci_[:, 1], color=COL[pool], alpha=0.15, lw=0)
        ax.plot(ls, est, color=COL[pool], lw=2, marker=MARK[pool], ms=4, label=LABEL[pool])
    fin = LAYERS["final_embedding"][key]
    ax.errorbar([26.5], [fin["est"]], yerr=[[fin["est"] - fin["ci"][0]], [fin["ci"][1] - fin["est"]]],
                fmt="D", color="#555555", ms=6, capsize=3, lw=1.2)
    ax.set_xticks([0, 5, 10, 15, 20, 24, 26.5]); ax.set_xticklabels(["0", "5", "10", "15", "20", "24", "final\nemb."])
    if key != "race_probe_bal_acc":
        ax.axhline(0, color="#999999", lw=0.8)
    ax.set_title(title, fontsize=11); ax.set_xlabel("depth (CLIP block)", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.set_xlim(-0.5, 28); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    lo, hi = ax.get_ylim()
    if key == panels[0][0]:                                   # label the shading once
        ax.text(22, hi, "blocks F fine-tunes", ha="center", va="top", fontsize=9, color="#333333")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h + [plt.Line2D([], [], color="#555555", marker="D", ls="")], l + ["linear readout of the final CLIP embedding"],
           loc="upper center", ncol=3, frameon=False, fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.show()'''

TEEN_FIG = r'''# figure: teenagers (10-17) flagged as children, per group and model, with 95% CIs
FIG_MODELS = ["A", "E_inv", "F1_1", "F1_4", "F2"]
FIG_NAMES = {"A": "A\nbaseline", "E_inv": "E\nadversary", "F1_1": "F1-1\nLoRA, 1 block",
             "F1_4": "F1-4\nLoRA, 4 blocks", "F2": "F2\nLoRA + adversary"}
GCOL = {"White": "#257de0", "Black": "#f47230", "Asian": "#00b894", "Indian": "#f2a600"}
GMARK = {"White": "o", "Black": "s", "Asian": "^", "Indian": "D"}
OFF = {"White": -0.24, "Asian": -0.08, "Indian": 0.08, "Black": 0.24}
fig, ax = plt.subplots(figsize=(9, 4.4))
for g in ["White", "Asian", "Indian", "Black"]:
    est = np.array([FIG_RESULTS[m]["by_group"][g]["tpr_teen"]["est"] for m in FIG_MODELS])
    ci_ = np.array([FIG_RESULTS[m]["by_group"][g]["tpr_teen"]["ci"] for m in FIG_MODELS], float)
    ax.errorbar(np.arange(len(FIG_MODELS)) + OFF[g], est, yerr=[est - ci_[:, 0], ci_[:, 1] - est], fmt=GMARK[g],
                color=GCOL[g], ms=7, capsize=3, lw=1.5,
                label=f"{g} (n = {FIG_RESULTS['A']['by_group'][g]['n_teen_10_17']})")
ax.set_xticks(range(len(FIG_MODELS))); ax.set_xticklabels([FIG_NAMES[m] for m in FIG_MODELS], fontsize=9)
ax.set_ylabel("share of 10-17-year-olds flagged as children"); ax.set_ylim(0, 1)
ax.set_title("Teenagers detected, by group and model (95% CI)", fontsize=11)
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
plt.tight_layout(); plt.show()'''


CONSTANTS = '''# Fixed settings (chosen before any model was trained; same for every condition)
from types import SimpleNamespace
C = SimpleNamespace(
    SEED=0, N_FOLDS=5, N_BOOTSTRAP=2000, ALPHA=0.05,
    CHILD_AGE_THRESHOLD=18,                 # flagged as a child if predicted age < 18
    MINOR_MAX_AGE=17, ADULT_FPR_RANGE=(20, 59),
    MINOR_STRATA=[(0, 9), (10, 17)],
    STRATUM_WEIGHTS={"0-9": 0.7234, "10-17": 0.2766},   # same age weights for every group
    FOLD_AGE_BANDS=[(0, 9), (10, 17), (18, 19), (20, 39), (40, 59), (60, 200)],
    UTKFACE_RACES={0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"},
    TESTED_GROUPS=["White", "Black", "Asian", "Indian"],  # "Others" is trained on, not reported
    PRIMARY_CONTRAST=("White", "Black"),
    SUCCESS={"small_gap_max": 0.03, "adult_fpr_max": 0.05, "adult_fpr_vs_A": 0.02,
             "mae_noninferiority_years": 0.5},
    TUNING={"tpr_drop_max": 0.02},
    HOLM_FAMILY=["E_inv", "F1_1", "F1_4", "F2"],
)
UTKFACE = {"hf_repo": "py97/UTKFace-Cropped", "revision": "e80f21fb21fa3631380c3cb634b79be3ac2f4cba",
           "file": "UTKFace.tar.gz",
           "sha256": "2c0655397b498e81b82d685ee74bee8c2e4364a5897caf3afec6ea48929024a7",
           "n_records": 23705}
CLIP_ARCH = "ViT-L-14"
CLIP_WEIGHTS = {"hf_repo": "timm/vit_large_patch14_clip_224.openai",
                "revision": "18d0535469bb561bf468d76c1d73aa35156c922b",
                "file": "open_clip_model.safetensors",
                "sha256": "9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e"}
'''

TRAIN = r'''# ── Age head, model E and the out-of-fold loop (my implementation) ───────────
import itertools, time
import numpy as np
import torch
import torch.nn as nn

GRID_A = {"hidden": [0, 512], "lr": [1e-3, 3e-4], "weight_decay": [1e-4, 1e-2]}
FIXED_A = {"max_epochs": 60, "batch_size": 256, "dropout": 0.1, "loss": "l1", "method": "plain"}
GRID_E = {"hidden": [512], "lr": [1e-3, 3e-4], "weight_decay": [1e-4, 1e-2],
          "adv_lambda": [0.1, 0.3, 1.0, 3.0], "adv_target": ["max_ce", "prior"]}
FIXED_E = {**FIXED_A, "method": "adv_inv", "adv_hidden": 128, "adv_lr": 1e-2, "adv_steps": 5,
           "adv_weight_decay": 1e-4, "leakage_probe": True}


def grid_settings(grid):
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]


def _l2(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


class Standardiser:
    """L2-normalise, then z-score with statistics from the training rows only."""

    def fit(self, X):
        Z = _l2(X)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((_l2(X) - self.mu) / self.sd).astype(np.float32)


def make_head(dim, hidden, dropout):
    """Age head: linear, or MLP = Linear + GELU (= z, 512 numbers) -> Dropout -> Linear."""
    if hidden == 0:
        return nn.Linear(dim, 1)
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


def make_adversary(dim, hidden, n_classes):
    """Race classifier on z (model E)."""
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def predict(model, X):
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        Xt = X if torch.is_tensor(X) else torch.from_numpy(X)
        return model(Xt.to(dev)).squeeze(1).cpu().numpy().astype(float)


def encode(model, X):
    """z = output of the MLP's hidden layer."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 4096):
            out.append(model[:2](torch.from_numpy(np.ascontiguousarray(X[b:b + 4096])).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def fit_head(Xtr, ytr, s, epochs, seed, device, Xval=None, gtr=None, atr=None):
    """Train one age head. Returns (predict_fn, per-epoch validation predictions, info).

    method 'plain' (model A): L1 on the standardised age.
    method 'adv_inv' (model E): per batch, (1) adv_steps updates of the race adversary on
    z with the MLP fixed, then (2) one update of the MLP on
    L1(age) - lambda * CE(race | z)  [target 'max_ce']  or
    L1(age) + lambda * KL(race base rates || adversary's guess)  [target 'prior'].
    lambda = 0 gives exactly model A (the adversary uses its own random-number stream).
    """
    method = s.get("method", "plain")
    if method not in ("plain", "adv_inv") or s["loss"] != "l1" \
            or s.get("adv_target", "max_ce") not in ("max_ce", "prior"):
        raise ValueError(f"unknown method / loss / adv_target in {s}")
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make_head(Xtr.shape[1], s["hidden"], s["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    loss_fn = nn.L1Loss()
    y_mu, y_sd = float(np.mean(ytr)), float(np.std(ytr)) + 1e-6
    X = torch.from_numpy(Xtr).to(device)
    y = torch.from_numpy(((ytr - y_mu) / y_sd).astype(np.float32)).to(device)

    def predict_fn(Xn):
        return predict(model, Xn) * y_sd + y_mu

    if s["hidden"] > 0:
        predict_fn.encode = lambda Xn: encode(model, Xn)
    predict_fn.model, predict_fn.y_mu, predict_fn.y_sd = model, y_mu, y_sd   # model F starts from A's head
    info = {"method": method}
    if method == "adv_inv":
        classes = sorted(set(np.asarray(gtr).tolist()))
        rid = torch.from_numpy(np.searchsorted(classes, np.asarray(gtr))).to(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 7919)
            adv = make_adversary(s["hidden"], s["adv_hidden"], len(classes))
        adv = adv.to(device)
        opt_adv = torch.optim.AdamW(adv.parameters(), lr=s["adv_lr"], weight_decay=s["adv_weight_decay"])
        ce_fn = nn.CrossEntropyLoss()
        lam, n_adv, target = float(s["adv_lambda"]), int(s["adv_steps"]), s.get("adv_target", "max_ce")
        log_prior = torch.log(torch.bincount(rid, minlength=len(classes)).float() / len(rid))
        enc, head = model[:2], model[2:]
        nC = len(classes)
        hist = {"adv_bal_acc": [], "adv_ce": []}

    Xv = torch.from_numpy(Xval).to(device) if Xval is not None else None
    val_preds = [] if Xval is not None else None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(X), generator=g)
        if method == "adv_inv":
            conf = torch.zeros(nC, nC, dtype=torch.long, device=device)
            ce_sum = 0.0
        for b in order.split(s["batch_size"]):
            b = b.to(device)
            if method == "adv_inv":
                zb = enc(X[b])
                zd = zb.detach()
                for _ in range(n_adv):                    # (1) adversary, MLP fixed
                    opt_adv.zero_grad()
                    ce_fn(adv(zd), rid[b]).backward()
                    opt_adv.step()
                opt.zero_grad()                           # (2) MLP
                out = head(zb).squeeze(1)
                logits = adv(zb)
                ce = ce_fn(logits, rid[b])
                loss = loss_fn(out, y[b])
                if lam != 0 and target == "max_ce":
                    loss = loss - lam * ce
                elif lam != 0:
                    logp = torch.log_softmax(logits, 1)
                    loss = loss + lam * (log_prior.exp() * (log_prior - logp)).sum(1).mean()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    conf += torch.bincount(rid[b] * nC + logits.argmax(1), minlength=nC * nC).view(nC, nC)
                    ce_sum += float(ce) * len(b)
                continue
            opt.zero_grad()
            out = model(X[b]).squeeze(1)
            loss_fn(out, y[b]).backward()
            opt.step()
        if method == "adv_inv":
            c = conf.cpu().numpy()
            hist["adv_bal_acc"].append(float(np.mean(np.diag(c) / np.maximum(c.sum(1), 1))))
            hist["adv_ce"].append(ce_sum / len(X))
        if Xv is not None:
            val_preds.append(predict_fn(Xv))
    if method == "adv_inv":
        info.update({"adv_classes": classes, "adv_chance_bal_acc": 1.0 / nC,
                     "adv_bal_acc_by_epoch": hist["adv_bal_acc"], "adv_ce_by_epoch": hist["adv_ce"]})
    return predict_fn, (np.stack(val_preds) if val_preds is not None else None), info


# ── tuning rule on the validation fold ───────────────────────────────────────
def selection_stats(pred, y, groups, per_group=False):
    pred, y, groups = np.asarray(pred), np.asarray(y), np.asarray(groups)
    flag = pred < C.CHILD_AGE_THRESHOLD
    lo, hi = C.ADULT_FPR_RANGE
    tprs, fprs = {}, {}
    for g in C.TESTED_GROUPS:
        m = groups == g
        t = 0.0
        for (a, b), w in zip(C.MINOR_STRATA, C.STRATUM_WEIGHTS.values()):
            s = m & (y >= a) & (y <= b)
            t += w * flag[s].mean() if s.any() else float("nan")
        tprs[g] = t
        ad = m & (y >= lo) & (y <= hi)
        fprs[g] = float(flag[ad].mean()) if ad.any() else float("nan")
    out = {"mae": float(np.abs(pred - y).mean()),
           "worst_group_tpr": float(np.nanmin(list(tprs.values()))),
           "max_adult_fpr": float(np.nanmax(list(fprs.values()))),
           "feasible": bool(np.nanmax(list(fprs.values())) <= C.SUCCESS["adult_fpr_max"])}
    if per_group:
        out["tpr_by_group"] = {g: float(t) for g, t in tprs.items()}
    return out


def group_tpr(pred, y, groups):
    return selection_stats(pred, y, groups, per_group=True)["tpr_by_group"]


def group_fpr_mae(pred, y, groups):
    pred, y, groups = np.asarray(pred), np.asarray(y), np.asarray(groups)
    flag = pred < C.CHILD_AGE_THRESHOLD
    lo, hi = C.ADULT_FPR_RANGE
    fpr = {}
    for g in C.TESTED_GROUPS:
        ad = (groups == g) & (y >= lo) & (y <= hi)
        fpr[g] = float(flag[ad].mean()) if ad.any() else float("nan")
    return {"fpr": fpr, "mae": float(np.abs(pred - y).mean())}


def _excess(delta):
    """Non-negative violation; NaN becomes +inf so missing strata never look feasible."""
    return float("inf") if not np.isfinite(delta) else max(0.0, float(delta))


def selection_stats_v3(pred, y, groups, ref):
    """A setting is allowed only if, on the validation fold, every group's adult FPR is at
    most min(5%, A's + 2 points), MAE is at most A's + 0.5 years and no group's minor TPR
    falls more than 2 points below A's. Among allowed: best worst-group TPR, then lower MAE."""
    st = selection_stats(pred, y, groups)
    cur = group_fpr_mae(pred, y, groups)
    S = C.SUCCESS
    excess = [_excess(cur["fpr"][g] - min(S["adult_fpr_max"], ref["fpr"][g] + S["adult_fpr_vs_A"]))
              for g in C.TESTED_GROUPS]
    mae_excess = _excess(cur["mae"] - (ref["mae"] + S["mae_noninferiority_years"]))
    n_viol = sum(e > 0 for e in excess) + (mae_excess > 0)
    tpr = group_tpr(pred, y, groups)
    tpr_excess = [_excess((ref["tpr"][g] - C.TUNING["tpr_drop_max"]) - tpr[g]) for g in C.TESTED_GROUPS]
    n_tpr = sum(e > 0 for e in tpr_excess)
    return {**st, "fpr_by_group": cur["fpr"], "tpr_by_group": tpr,
            "feasible": n_viol == 0 and n_tpr == 0, "n_violations": n_viol + n_tpr,
            "fpr_excess": float(sum(excess)), "tpr_excess": float(sum(tpr_excess)),
            "mae_excess": float(mae_excess)}


def rank_key(st, rule):
    if not np.isfinite(st["mae"]):
        return (float("inf"),)
    if rule == "mae":
        return (st["mae"],)
    if not np.isfinite(st.get("worst_group_tpr", float("nan"))):
        return (float("inf"),)
    return (not st["feasible"], st["n_violations"], st["fpr_excess"], st["tpr_excess"],
            st["mae_excess"], -st["worst_group_tpr"], st["mae"])


def reference_A(rA, X, y, groups, tr_in, va, st, seed, k, device):
    """A's chosen setting for fold k, retrained on the same training folds (A's own seed)."""
    i = grid_settings(GRID_A).index({kk: rA["chosen"][kk] for kk in GRID_A})
    s = {**FIXED_A, **grid_settings(GRID_A)[i]}
    _, vp, _ = fit_head(st(X[tr_in]), y[tr_in], s, rA["epochs"], seed + 1000 * k + i, device, st(X[va]))
    ref = group_fpr_mae(vp[-1], y[va], groups[va])
    ref["tpr"] = group_tpr(vp[-1], y[va], groups[va])
    ref["mae_diff_vs_A_record"] = ref["mae"] - rA["inner_val_mae"]
    return ref


def leakage_fold(X, y, groups, tr_all, te, st, predict_fn, recA, seed, k, device, probe_out):
    """Race probe on z of this model, on z of model A, and on the CLIP inputs (test fold k)."""
    Xtr, Xte = st(X[tr_all]), st(X[te])
    pfA, _, _ = fit_head(Xtr, y[tr_all], {**FIXED_A, **recA["chosen"]}, recA["epochs"], seed + 1000 * k, device)
    reps = {"model": (predict_fn.encode(Xtr), predict_fn.encode(Xte)),
            "A": (pfA.encode(Xtr), pfA.encode(Xte)), "clip_raw": (Xtr, Xte)}
    out = {"A_refit_test_mae": float(np.abs(pfA(Xte) - y[te]).mean())}
    for name, (Ztr, Zte) in reps.items():
        p = fit_predict_probe(Ztr, groups[tr_all], Zte, seed)
        probe_out.setdefault(name, np.full(len(y), None, dtype=object))[te] = p
        out[f"bal_acc_{name}"] = balanced_accuracy(p, groups[te])
    return out


def oof_predictions(X, y, folds, grid, fixed, device="cpu", seed=None, log=print, groups=None,
                    select="mae", ref_A=None, probe_out=None, prep=None):
    """Out-of-fold predictions: for each test fold k, tune on folds != k, (k+1)%5 with
    validation fold (k+1)%5, refit on all four training folds, predict fold k."""
    seed = C.SEED if seed is None else seed
    K = int(folds.max()) + 1
    pred, record = np.full(len(y), np.nan), []
    for k in range(K):
        t0, v = time.time(), (k + 1) % K
        tr_in, va, tr_all, te = (folds != k) & (folds != v), folds == v, folds != k, folds == k
        fit_prep = (lambda m: Standardiser().fit(X[m])) if prep is None else \
            (lambda m: prep(X[m], None if groups is None else groups[m], y[m]))
        st = fit_prep(tr_in)
        ref = reference_A(ref_A[k], X, y, groups, tr_in, va, st, seed, k, device) if select != "mae" else None
        trials = []
        for i, s in enumerate(grid_settings(grid)):
            s = {**fixed, **s}
            _, vp, _ = fit_head(st(X[tr_in]), y[tr_in], s, s["max_epochs"], seed + 1000 * k + i, device,
                                st(X[va]), None if groups is None else groups[tr_in], y[tr_in])
            stats = [{"mae": float(np.abs(p - y[va]).mean())} if select == "mae"
                     else selection_stats_v3(p, y[va], groups[va], ref) for p in vp]
            best = min(range(len(stats)), key=lambda e: rank_key(stats[e], select))
            trials.append({"setting": {k2: s[k2] for k2 in grid}, "best_epoch": best + 1,
                           "val_mae": stats[best]["mae"], "_key": rank_key(stats[best], select),
                           **({} if select == "mae" else {"val_worst_group_tpr": stats[best]["worst_group_tpr"],
                                                         "val_feasible": stats[best]["feasible"]})})
        win = min(trials, key=lambda t: t["_key"])
        s = {**fixed, **win["setting"]}
        st = fit_prep(tr_all)
        predict_fn, _, info = fit_head(st(X[tr_all]), y[tr_all], s, win["best_epoch"], seed + 1000 * k, device,
                                       None, None if groups is None else groups[tr_all], y[tr_all])
        pred[te] = predict_fn(st(X[te]))
        rec = {"test_fold": k, "chosen": win["setting"], "epochs": win["best_epoch"],
               "inner_val_mae": win["val_mae"], "test_mae": float(np.abs(pred[te] - y[te]).mean()),
               "refit_info": info, "seconds": round(time.time() - t0, 1)}
        if select != "mae":
            rec["inner_val_worst_group_tpr"] = win["val_worst_group_tpr"]
            rec["reference_A_mae_diff"] = ref["mae_diff_vs_A_record"]
        if fixed.get("leakage_probe"):
            rec["leakage_probe"] = leakage_fold(X, y, groups, tr_all, te, st, predict_fn, ref_A[k], seed, k,
                                                device, probe_out)
        record.append(rec)
        log(f"fold {k}: chose {win['setting']} x {win['best_epoch']} epochs, test MAE {rec['test_mae']:.2f} "
            f"({rec['seconds']:.0f} s)")
    return pred, record
'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")}


def build():
    cells = []
    A = cells.append
    A(md("""
# DLP Term Project: Does a Fairness Fix Have to Change CLIP? Adversarial Training vs. Fine-Tuning for Child/Adult Detection

---

**Due date:** 2026.12.17 23:59

**Submission:** `202555404_IsaacMutuma.ipynb`, `202555404_IsaacMutuma_Report.pdf` and a 10-minute video.

**Track:** C (free topic), linked to Track A (ViT fine-tuning) and Track B (adversarial training).
"""))
    A(md('<h2><span style="color:blue">[202555404] [Isaac Mutuma]</span> </h2>'))
    A(md("""
| Step | What it does |
|---|---|
| **0. Setup** | Packages, GPU check, which parts to run |
| **1. Data** | Downloads UTKFace (pinned version, checked by SHA-256) and reads age and race from the file names |
| **2. CLIP features** | Pinned CLIP ViT-L/14 (OpenAI weights, QuickGELU checked), one 768-number embedding per image |
| **3. Folds** | 5 fixed folds (seed 0), balanced by race and age |
| **4. Evaluation code** | Detection rates, the White − Black gap, paired bootstrap, Holm |
| **5. Model code** | Age head (A), adversarial training (E), leakage probe, LEACE: *my implementation* |
| **6. Experiments** | A and E, each started with the three sentences |
| **7. Fine-tuning (F1-1, F1-4, F2)** | LoRA inside CLIP |
| **8. Re-check** | Main comparison with 3 seeds |
| **9. Follow-up questions** | Three questions that came from my results (9.3: where in CLIP the bias appears) |
| **10. Visual cases and demo** | Fixed random draw of UTKFace children's faces with true ages and out-of-fold verdicts |
| **11. Limits and conclusion** | |
| **12. Experiment log** | Settings, epochs, updates, seeds and run time of every run |

**Ethics.** No images of children are generated. UTKFace photos are never committed to git; the repo notebook stays output-stripped and `figures/` contains charts only. Real faces appear only in Step 10 of the executed submission notebook (fixed random draw with seed 0, shown as provided by UTKFace, no file names or ids shown; UTKFace non-commercial research use, copyright remains with owners).
"""))

    A(md("""
## Question, prediction and success criteria

**Why.** Datasets for text-to-image models are filtered with automatic child detectors, to lower the risk that the models learn to generate child sexual abuse material (Crețu et al., 2026). In my earlier audit on UTKFace, all five detectors I tested missed Black minors more often than White minors, by 4 to 10 points after adjusting for age, mostly among 10 to 17-year-olds, whom they judge older than they are.

**Question.** If I build a child/adult classifier on CLIP, can I make it as accurate for Black teenagers as for White teenagers by training only on top of CLIP's frozen features, or do I have to change CLIP itself?

**Prediction (written before the experiments).** An adversary on top of the frozen features (E) will have only a small effect, and a probe will still read race from its features, because the bias is already in CLIP's embeddings. Fine-tuning CLIP's last blocks with LoRA (F) has the best chance of narrowing the gap, but may overfit, because there are only 126 Black teenagers.

**Success criteria (fixed before any model was trained).** A model *closes* the gap if (1) its gap is significantly smaller than A's (one-sided paired bootstrap, Holm-corrected p < 0.05), (2) the gap is at most 3 points and clearly below A's, (3) adult false alarms stay at most 5% in every group and at most 2 points above A's, and (4) age error rises by at most 0.5 years (upper CI bound). It *narrows* the gap if (1), (3) and (4) hold.
"""))
    A(md("## 0. Setup\n\nRuns on Colab (Runtime → Change runtime type → T4) or in Jupyter on the course GPU server (set `GPU_ID` below to your assigned GPU). Approximate time on a T4: data and CLIP features 25 min, A 5 min, E 90 min, follow-up 1 60 min, follow-up 2 25 min; fine-tuning (F1-1, F1-4, F2) about 2 hours on the server's RTX A5000, or it loads the saved F predictions when `RUN[\"F\"]` is False. Set a part to `False` to skip it."))
    A(code("""
import datetime
print("This code is written at " + str(datetime.datetime.now()))
"""))
    A(code("""
!pip -q install open_clip_torch==3.3.0
GPU_ID = None   # course GPU server: set to your assigned GPU id, e.g. "2"; on Colab leave None
import os
if GPU_ID is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_ID)   # must be set before torch starts
RUN = {"A": True, "E": True, "followup1": True, "followup2": True, "F": False, "recheck": False,
       "followup3": False, "demo": True}
import os, json, math, hashlib, tarfile, re, time, urllib.request
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
%matplotlib inline
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORK = Path("/content/work") if Path("/content").exists() else Path("work")
WORK.mkdir(parents=True, exist_ok=True)
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "",
      "| torch", torch.__version__)
"""))
    A(code(CONSTANTS))

    A(md("## 1. Data: UTKFace\n\n23,705 face photos. Age, gender and race come from the file name `age_gender_race_date.jpg`. Three files have malformed names and are skipped. Faces are only shown in Step 10's fixed random draw (never committed to git)."))
    A(code(r'''
def sha256(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()

from huggingface_hub import hf_hub_download
tar_path = hf_hub_download(UTKFACE["hf_repo"], UTKFACE["file"], revision=UTKFACE["revision"], repo_type="dataset")
assert sha256(tar_path) == UTKFACE["sha256"], "UTKFace archive does not match the pinned version"
img_dir = WORK / "UTKFace"
if not img_dir.exists():
    with tarfile.open(tar_path) as t:
        safe = [m for m in t.getmembers() if m.isfile() and ".." not in PurePosixPath(m.name).parts
                and not PurePosixPath(m.name).is_absolute()]
        t.extractall(WORK, members=safe)
    cand = [p for p in WORK.iterdir() if p.is_dir() and p.name.lower().startswith("utkface") and p != img_dir]
    if cand: cand[0].rename(img_dir)

NAME = re.compile(r"^(\d+)_([01])_([0-4])_(\d+)")
rows = []
for p in sorted(img_dir.iterdir()):
    m = NAME.match(p.name)
    if m and p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
        rows.append({"id": p.name.split(".")[0], "age": float(m[1]),
                     "gender": "male" if int(m[2]) == 0 else "female",
                     "group": C.UTKFACE_RACES[int(m[3])], "path": str(p)})
df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
assert len(df) == UTKFACE["n_records"], len(df)
df["band"] = pd.cut(df.age, [-1, 9, 17, 19, 39, 59, 200], labels=["0-9", "10-17", "18-19", "20-39", "40-59", "60+"])
display(pd.crosstab(df.group, df.band, margins=True))
'''))

    A(md("## 2. CLIP ViT-L/14 features\n\nThe OpenAI weights were trained with QuickGELU; loading them from a file makes `open_clip` silently use plain GELU, so I force QuickGELU and check that no GELU layer is left. Each image becomes one 768-number embedding (before L2 normalisation). The result is cached in `WORK`."))
    A(code(r'''
import open_clip
from PIL import Image

def load_clip(device):
    path = hf_hub_download(CLIP_WEIGHTS["hf_repo"], CLIP_WEIGHTS["file"], revision=CLIP_WEIGHTS["revision"])
    assert sha256(path) == CLIP_WEIGHTS["sha256"], "CLIP weights do not match the pinned version"
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=path, force_quick_gelu=True)
    names = [type(m).__name__ for m in model.modules()]
    assert names.count("QuickGELU") > 0 and names.count("GELU") == 0, "CLIP must use QuickGELU"
    return model.eval().to(device), preprocess

emb_file = WORK / "utkface_clip_vitl14.npz"
if emb_file.exists():
    z = np.load(emb_file, allow_pickle=False)
    assert list(z["ids"]) == list(df.id)
    X = z["emb"]
else:
    clip_model, preprocess = load_clip(DEVICE)
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(df)
        def __getitem__(self, i): return preprocess(Image.open(df.path[i]).convert("RGB"))
    out, t0 = [], time.time()
    with torch.no_grad():
        for x in torch.utils.data.DataLoader(DS(), batch_size=128, num_workers=2):
            out.append(clip_model.encode_image(x.to(DEVICE)).float().cpu().numpy())
    X = np.concatenate(out).astype(np.float32)
    np.savez(emb_file, ids=df.id.values, emb=X)
    print(f"embedded {len(X)} images in {time.time() - t0:.0f} s")
ages, groups = df.age.values.astype(float), df.group.values
print("embeddings:", X.shape, "| sha256", sha256(emb_file)[:16])
'''))

    A(md("## 3. Folds\n\nStratified 5-fold split over race × age band (seed 0, ids sorted). Every image is predicted by a model that never saw it. For test fold *k*, settings are tuned on fold (*k*+1) mod 5 and the model is refit on the other four folds."))
    A(code(module_code("src/folds.py") + '''
fold_of = make_folds(list(df.id), list(groups), list(ages))
folds = np.array([fold_of[i] for i in df.id])
display(pd.crosstab(folds, groups))
'''))

    A(md("## 4. Evaluation code\n\nAge-stratified detection rate (TPR) of minors with the same age weights for every group, adult false-positive rate (FPR, ages 20–59), age error, and the White − Black gap. Confidence intervals: 2,000 bootstrap resamples within each group; every model is scored on the same resamples, so comparisons with model A are paired. Ported from my earlier audit."))
    A(code(module_code("src/metrics.py")))
    A(md("### Leakage probe (my implementation)\n\nAfter training, a new logistic regression tries to read race from a representation. Score: balanced accuracy over the 5 groups (chance 0.20)."))
    A(code(module_code("src/leakage.py")))

    A(md("## 5. Model code (my implementation)"))
    A(code(TRAIN))

    A(md("""
## 6. Experiments

### 6.1 Model A (baseline)
1. **I wonder:** does an age head trained on UTKFace's own ages, on frozen CLIP features, keep the zero-shot gap?
2. **I predict, because:** a gap still appears, probably smaller than zero-shot CLIP's 10 points, because the head learns from UTKFace's own age labels.
3. **To check, I will change** nothing (baseline) **and keep** the folds, the 8-setting grid and the selection by validation MAE fixed for every later model.
"""))
    A(code(f'''
GITHUB = "{GITHUB_RAW}/results"
def committed(rel):
    """My committed result for comparison (aggregate numbers only)."""
    with urllib.request.urlopen(f"{{GITHUB}}/{{rel}}") as r:
        return json.loads(r.read())

d_ref = None
def evaluate(name, pred):
    d = prepare(frame(df.id.values, groups, ages, pred))
    global d_ref, plan
    if d_ref is None:
        d_ref, plan = d, BootPlan(d)
    rep = model_report(d, plan)
    g = rep["tpr_gap_W_minus_B"]
    print(f"{{name}}: W-B gap {{g['est']:.3f}} [{{g['ci'][0]:.3f}}, {{g['ci'][1]:.3f}}], MAE {{rep['mae_overall']['est']:.2f}}")
    return d, rep

RESULTS, RECORDS, PAIRED, CONTROLS, OOF_PREDS = {{}}, {{}}, {{}}, {{}}, {{}}
if RUN["A"]:
    predA, RECORDS["A"] = oof_predictions(X, ages, folds, GRID_A, FIXED_A, DEVICE, groups=groups, select="mae")
    OOF_PREDS["A"] = predA
    dA, RESULTS["A"] = evaluate("A", predA)
    refA = [{{"chosen": r["chosen"], "epochs": r["epochs"], "inner_val_mae": r["inner_val_mae"]}} for r in RECORDS["A"]]
    print("committed result:", round(committed("models/A.json")["report"]["tpr_gap_W_minus_B"]["est"], 3))
'''))
    A(md("**After running** (this RTX A5000 run, `results/submission_run/notebook_F_results.json`) — **I observed:** the White − Black gap is **10.8 points** (95% CI 7.5 to 14.0), slightly larger than zero-shot CLIP's 10.0 and matching the earlier Colab T4 run (11.0 points, `results/models/A.json`). A catches **47.6%** of Black and **80.1%** of White 10–17-year-olds, and over-estimates Black minors' ages by **1.85 years** more than White minors'. Adult false alarms stay at most **0.6%** in every group (Black 0.3%); MAE **4.43 years**. **Interpretation:** training on UTKFace's own ages does not remove the gap; my prediction that it would shrink was wrong. The gap comes from systematic over-estimation of Black minors' ages, which pushes Black teenagers past 18."))
    A(md("""
### 6.2 Model E (adversarial training on frozen CLIP features)
1. **I wonder:** can adversarial training on frozen CLIP features remove the race information that makes Black teenagers look older, and close the gap at 18?
2. **I predict, because:** a small effect; a probe will still recover race from its representation, because the bias is in CLIP's embeddings, which E cannot change.
3. **To check, I will change** only the training (a race adversary on the MLP's hidden layer, 5 adversary steps per MLP step, two targets, λ ∈ {0.1, 0.3, 1, 3}) **and keep** the folds, loss, budget, tuning rule and evaluation of A. Control: λ = 0 gives exactly model A.
"""))
    A(code('''
if RUN["E"]:
    probe_E = {}
    predE, RECORDS["E_inv"] = oof_predictions(X, ages, folds, GRID_E, FIXED_E, DEVICE, groups=groups,
                                              select="worst_group_v3", ref_A=refA, probe_out=probe_E)
    OOF_PREDS["E_inv"] = predE
    dE, RESULTS["E_inv"] = evaluate("E", predE)
    PAIRED["E_inv"] = paired_vs_A(dA, dE, plan)
    LEAK_E = summarise(probe_E, groups)
    for n, r in LEAK_E["bal_acc"].items():
        print(f"race probe on {n:9s}: {r['est']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  (chance 0.20)")
'''))
    A(md("**After running** (this RTX A5000 run) — **I observed:** the gap is **11.7 points** (95% CI 7.8 to 15.4); the reduction against A is **−1.0 points** (95% CI −3.8 to +1.6, p = 0.757), with MAE **4.58** (+0.15 years) and max adult FPR 0.6% (matching the earlier Colab T4 run's null result: 10.6 points, +0.4 reduction, p = 0.36). During training the adversary was pushed down, yet a fresh linear probe still reads race from E's hidden layer just as easily as from A's (**0.817** [0.812, 0.823] vs A **0.819** vs raw CLIP **0.823**; chance 0.20). The tuning rule picked the `max_ce` ('make the adversary wrong') target in every fold. **Interpretation:** the adversary was fooled, but race was not removed, as I predicted. **Not yet certain:** whether actually removing race would close the gap; this became follow-up 1."))
    A(md("""
### 6.2b Fair-comparison controls: same selection rule on A (`A_v3`) and post-hoc threshold calibration
Because Model A selects its checkpoint by validation MAE while E and F select by worst-group minor TPR under adult-FPR and MAE guards (`worst_group_v3`), a raw A vs. E/F comparison mixes *training method* with *checkpoint-selection rule*. To separate the two cleanly (outside the pre-registered four-model Holm family):
1. **`A_v3` (selection-rule control):** re-run plain Model A (`GRID_A`, `FIXED_A`, no adversary, no fine-tuning) with the exact same `worst_group_v3` selection rule used by E and F.
2. **Post-hoc threshold calibration controls on Model A (strictly out-of-fold):** for each test fold *k*, choose cutoffs only on the four training folds (`folds != k`) and evaluate on `folds == k`:
   - **`A_thresh_global`:** largest global age cutoff *t* ≥ 18.0 that keeps every tested group's adult (20–59) FPR within min(5%, A + 2 pts) on the training folds.
   - **`A_thresh_black`:** smallest Black-only age cutoff *t*<sub>B</sub> ≥ 18.0 that matches White teenagers' (10–17) detection rate on the training folds (all other groups stay at 18.0), quantifying the exact adult (20–59 and 18–19) false-alarm cost of equalising teen detection by threshold alone.
"""))
    A(code('''
def oof_threshold_controls(pred, ages, groups, folds):
    """Leak-free out-of-fold post-hoc threshold controls on Model A's predicted ages.
    Thresholds are fit on folds != k and applied on folds == k via an equivalent shift
    pred - (t - 18.0) so downstream `< 18.0` classification matches `pred < t` exactly."""
    pred = np.asarray(pred, dtype=float)
    ages = np.asarray(ages, dtype=float)
    groups, folds = np.asarray(groups), np.asarray(folds)
    K = int(folds.max()) + 1
    lo, hi = C.ADULT_FPR_RANGE
    grid_t = np.round(np.arange(C.CHILD_AGE_THRESHOLD, 26.05, 0.1), 2)
    pred_glob, pred_blk = pred.copy(), pred.copy()
    ts_glob, ts_blk = [], []

    def _rate(mask, t):
        return float((pred[mask] < t).mean()) if mask.any() else 0.0

    for k in range(K):
        tr, te = folds != k, folds == k
        ad_masks = {g: tr & (groups == g) & (ages >= lo) & (ages <= hi) for g in C.TESTED_GROUPS}
        base_fpr = {g: _rate(ad_masks[g], C.CHILD_AGE_THRESHOLD) for g in C.TESTED_GROUPS}
        t_g = float(C.CHILD_AGE_THRESHOLD)
        for t in grid_t:
            if all(_rate(ad_masks[g], t) <= min(C.SUCCESS["adult_fpr_max"], base_fpr[g] + C.SUCCESS["adult_fpr_vs_A"])
                   for g in C.TESTED_GROUPS):
                t_g = float(t)
        pred_glob[te] = pred[te] - (t_g - C.CHILD_AGE_THRESHOLD)
        ts_glob.append(t_g)

        wt = pred[tr & (groups == "White") & (ages >= 10) & (ages <= 17)]
        bt = np.sort(pred[tr & (groups == "Black") & (ages >= 10) & (ages <= 17)])
        tpr_w = float((wt < C.CHILD_AGE_THRESHOLD).mean()) if len(wt) else 0.0
        k_idx = int(np.ceil(tpr_w * len(bt)))
        t_b = float(C.CHILD_AGE_THRESHOLD)
        if len(bt) and k_idx > 0:
            t_b = max(float(C.CHILD_AGE_THRESHOLD), float(bt[min(k_idx - 1, len(bt) - 1)] + 1e-6))
        pred_blk[te & (groups == "Black")] = pred[te & (groups == "Black")] - (t_b - C.CHILD_AGE_THRESHOLD)
        ts_blk.append(round(t_b, 2))
    return {"global_safe": (pred_glob, ts_glob), "black_matched": (pred_blk, ts_blk)}

if RUN["A"]:
    predA_v3, RECORDS["A_v3"] = oof_predictions(X, ages, folds, GRID_A, FIXED_A, DEVICE, groups=groups,
                                                select="worst_group_v3", ref_A=refA)
    OOF_PREDS["A_v3"] = predA_v3
    dA_v3, rep_Av3 = evaluate("A_v3 (same rule v3)", predA_v3)
    CONTROLS["A_v3"] = {"report": rep_Av3, "paired_vs_A": paired_vs_A(dA, dA_v3, plan),
                        "note": "same GRID_A/FIXED_A as A, selected by worst_group_v3"}

    th_ctrl = oof_threshold_controls(predA, ages, groups, folds)
    for key, label, desc in [
        ("global_safe", "A_thresh_global", "OOF global cutoff (adult FPR <= min(5%, A+2pts))"),
        ("black_matched", "A_thresh_black", "OOF Black-only cutoff matching White teen TPR"),
    ]:
        p_c, ts_c = th_ctrl[key]
        d_c, rep_c = evaluate(label, p_c)
        b18 = (groups == "Black") & (ages >= 18) & (ages <= 19)
        CONTROLS[label] = {"report": rep_c, "paired_vs_A": paired_vs_A(dA, d_c, plan),
                           "cutoffs_by_fold": ts_c,
                           "black_18_19_fpr": float((p_c[b18] < C.CHILD_AGE_THRESHOLD).mean()) if b18.any() else None,
                           "note": desc}

    ctrl_rows = []
    b18_mask = (groups == "Black") & (ages >= 18) & (ages <= 19)
    for label, rep_c, pair_c, p_c, note_c in [
        ("A (MAE rule)", RESULTS["A"], None, predA, "baseline, cutoff 18.0"),
        ("A_v3 (rule v3)", CONTROLS["A_v3"]["report"], CONTROLS["A_v3"]["paired_vs_A"], predA_v3, "same MLP as A, rule v3"),
        ("A_thresh_global", CONTROLS["A_thresh_global"]["report"], CONTROLS["A_thresh_global"]["paired_vs_A"],
         th_ctrl["global_safe"][0], f"cutoffs {th_ctrl['global_safe'][1]}"),
        ("A_thresh_black", CONTROLS["A_thresh_black"]["report"], CONTROLS["A_thresh_black"]["paired_vs_A"],
         th_ctrl["black_matched"][0], f"Black cutoffs {th_ctrl['black_matched'][1]}"),
    ]:
        g_c, bg_c = rep_c["tpr_gap_W_minus_B"], rep_c["by_group"]
        r_row = {
            "control": label,
            "gap (pts)": f"{100*g_c['est']:.1f} ({100*g_c['ci'][0]:.1f} to {100*g_c['ci'][1]:.1f})",
            "teen TPR B / W": f"{bg_c['Black']['tpr_teen']['est']:.3f} / {bg_c['White']['tpr_teen']['est']:.3f}",
            "Black adult 20-59 FPR": f"{bg_c['Black']['fpr_adult']['est']:.3f}",
            "Black 18-19 FPR": f"{float((p_c[b18_mask] < C.CHILD_AGE_THRESHOLD).mean()):.3f}",
            "max adult FPR": f"{max(x['fpr_adult']['est'] for x in bg_c.values()):.3f}",
            "gap reduction vs A": "-" if pair_c is None else (
                f"{100*pair_c['gap_reduction_A_minus_M']['est']:+.1f} "
                f"({100*pair_c['gap_reduction_A_minus_M']['ci'][0]:+.1f} to "
                f"{100*pair_c['gap_reduction_A_minus_M']['ci'][1]:+.1f})"),
            "setting / cutoffs": note_c,
        }
        ctrl_rows.append(r_row)
    display(pd.DataFrame(ctrl_rows))
'''))
    A(md("**Control takeaway (6.2b):** switching plain A to `worst_group_v3` (`A_v3`) does not narrow the gap (**11.8 pts**, −1.0 vs A, fold SD ±5.6 pts vs ±1.6 for A), ruling out selection-rule confounding. A leak-free global threshold (`A_thresh_global`, cutoffs `20.8–21.0`) trims the gap by only **+0.7 pts** (`10.0 pts`, p = 0.222) while lifting Black 18–19 FPR to **23.2%**. Forcing teen parity with a Black-only threshold (`A_thresh_black`, cutoffs `23.3–24.1`) collapses the gap to **2.4 pts** but breaks the 5% adult cap (**9.0%** Black 20–59 FPR and **67.9%** Black 18–19 FPR).\n\n### 6.3 Results so far"))
    A(code('''
def row(name, rep, paired=None):
    g, bg = rep["tpr_gap_W_minus_B"], rep["by_group"]
    out = {"model": name, "gap (points)": f"{100*g['est']:.1f} ({100*g['ci'][0]:.1f} to {100*g['ci'][1]:.1f})",
           "teen TPR Black / White": f"{bg['Black']['tpr_teen']['est']:.3f} / {bg['White']['tpr_teen']['est']:.3f}",
           "max adult FPR": f"{max(x['fpr_adult']['est'] for x in bg.values()):.3f}",
           "MAE": f"{rep['mae_overall']['est']:.2f}", "Black - White age error": f"{rep['age_err_gap_B_minus_W']['est']:+.2f}"}
    if paired:
        r = paired["gap_reduction_A_minus_M"]
        out["gap reduction vs A"] = f"{100*r['est']:+.1f} ({100*r['ci'][0]:+.1f} to {100*r['ci'][1]:+.1f}), p={r['p_one_sided']:.3f}"
    return out
display(pd.DataFrame([row(m, RESULTS[m], PAIRED.get(m) if m != "A" else None) for m in RESULTS]))
'''))
    A(md("### 6.4 Figures"))
    A(code('''
PRED = {k: v for k, v in [("A", globals().get("predA")), ("E", globals().get("predE"))] if v is not None}
if PRED:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, pr in PRED.items():                               # detection rate of minors by age
        for g, ls in [("White", "-"), ("Black", "--")]:
            m = groups == g
            tpr = [np.mean(pr[m & (ages == a)] < 18) for a in range(0, 18)]
            ax[0].plot(range(18), tpr, ls, label=f"{name} {g}")
    ax[0].set(xlabel="true age", ylabel="share flagged as child", title="Minors flagged as children"); ax[0].legend(fontsize=8)
    if "A" in PRED:                                             # predicted vs true age (model A)
        for g in ["White", "Black"]:
            m = (groups == g) & (ages <= 30)
            mean_pred = [PRED["A"][m & (ages == a)].mean() for a in range(0, 31)]
            ax[1].plot(range(31), mean_pred, label=g)
        ax[1].plot([0, 30], [0, 30], "k:", lw=1); ax[1].axhline(18, c="grey", lw=1)
        ax[1].set(xlabel="true age", ylabel="mean predicted age (A)", title="Over-estimation near 18"); ax[1].legend()
    else:
        ax[1].axis("off")
    if "E_inv" in RECORDS:                                      # E: adversary accuracy during training
        for r in RECORDS["E_inv"]:
            ax[2].plot(range(1, len(r["refit_info"]["adv_bal_acc_by_epoch"]) + 1), r["refit_info"]["adv_bal_acc_by_epoch"], label=f"fold {r['test_fold']}")
        ax[2].axhline(0.2, ls="--", c="grey", lw=1); ax[2].set(xlabel="epoch", ylabel="adversary balanced accuracy", ylim=(0, 1), title="E: adversary is fooled")
        ax[2].legend(fontsize=8)
    else:
        ax[2].axis("off")
    plt.tight_layout(); plt.show()
'''))

    A(md("""
## 7. Fine-tuning inside CLIP (F1-1, F1-4, F2)

### 7.1 F1-1 and F1-4
1. **I wonder:** if CLIP's last vision blocks are allowed to change, does the White − Black gap at 18 narrow, and how deep does the change need to go?
2. **I predict, because:** fine-tuning has the best chance of narrowing the gap, because it can change how CLIP encodes age itself, which E and LEACE could not; but it may overfit, since there are only 126 Black teenagers.
3. **To check, I will change** only which weights can learn: LoRA (rank 8, α = 16) on the query, key and value projections of the last block (F1-1) or the last 4 blocks (F1-4), with the rest of CLIP frozen, **and keep** the folds, L1 loss, age head (started from A's head, so step 0 equals A), the tuning rule (epoch ≤ 10 chosen on the validation fold) and the evaluation of A and E.

### 7.2 F2 (the better depth + E's adversary)
1. **I wonder:** does the adversary help once CLIP itself can change?
2. **I predict, because:** F2 narrows the gap more than F1, because once CLIP's blocks can change, the adversary can actually remove race from the features instead of only being fooled, as it was on frozen features. *(Recorded 25 Nov 2026, before any F run.)*
3. **To check, I will change** only one thing against F1: add E's adversary (make it wrong, λ = 1, 5 adversary steps per step), **and keep** everything else; F2 against F1 is the ablation of the adversary.

**Implementation (my implementation).** open_clip's attention keeps q, k and v in one packed weight; `LoRAAttention` computes the same attention plus the low-rank update. Because blocks 1–20 are frozen, each image's tokens entering block 21 are computed once and stored (fp16, ~12.5 GB), and training runs only the last 4 blocks.
"""))
    A(code(module_code("src/lora_clip.py")))
    A(code(module_code("src/train_f.py")))
    A(code('''
START, F_CONFIGS = 20, {"F1_1": [23], "F1_4": [20, 21, 22, 23]}
tok_file = WORK / "tokens_b20.f16"
if RUN["F"]:
    clip_model, preprocess = load_clip(DEVICE)
    visual = clip_model.visual.float()
    if not tok_file.exists():   # written to .tmp and renamed at the end, so an interrupted run never leaves a half cache
        tmp_file = tok_file.with_name(tok_file.name + ".tmp")
        cache = np.memmap(tmp_file, np.float16, "w+", shape=(len(df), 257, visual.transformer.width))
        with torch.no_grad():
            for b in range(0, len(df), 64):
                x = torch.stack([preprocess(Image.open(q).convert("RGB")) for q in df.path[b:b + 64]]).to(DEVICE)
                cache[b:b + 64] = tokens_before(visual, x, START).cpu().numpy().astype(np.float16)
        cache.flush(); del cache
        tmp_file.replace(tok_file)
    cache = np.memmap(tok_file, np.float16, "r", shape=(len(df), 257, visual.transformer.width))

def run_F(blocks, adversary, seed=C.SEED, save_fold0=None, probe_out=None):
    """Same protocol as E: epochs chosen on the validation fold (rule v3), refit on 4 folds."""
    pred, recs = np.full(len(ages), np.nan), []
    for k in range(C.N_FOLDS):
        v = (k + 1) % C.N_FOLDS
        tr_in, va, tr_all, te = (folds != k) & (folds != v), folds == v, folds != k, folds == k
        rA = refA[k]
        i = grid_settings(GRID_A).index({kk: rA["chosen"][kk] for kk in GRID_A})
        sA = {**FIXED_A, **rA["chosen"]}
        st_in, st_all = Standardiser().fit(X[tr_in]), Standardiser().fit(X[tr_all])
        ref_fn, vpA, _ = fit_head(st_in(X[tr_in]), ages[tr_in], sA, rA["epochs"], seed + 1000 * k + i, DEVICE, st_in(X[va]))
        ref = group_fpr_mae(vpA[-1], ages[va], groups[va]); ref["tpr"] = group_tpr(vpA[-1], ages[va], groups[va])
        refit_fn, _, _ = fit_head(st_all(X[tr_all]), ages[tr_all], sA, rA["epochs"], seed + 1000 * k, DEVICE)
        r_in, r_va, r_all, r_te = (np.flatnonzero(m) for m in (tr_in, va, tr_all, te))
        _, vp, info_t = fit_f(cache, r_in, ages[r_in], groups[r_in], ref_fn, st_in.mu, st_in.sd, visual, START, blocks,
                              FIXED_F, FIXED_F["max_epochs"], seed + 1000 * k, DEVICE, rows_val=r_va, adversary=adversary)
        stats = [selection_stats_v3(p_, ages[r_va], groups[r_va], ref) for p_ in vp]
        best = min(range(len(stats)), key=lambda e: rank_key(stats[e], "v3"))
        bt_va = (groups[r_va] == "Black") & (ages[r_va] >= 10) & (ages[r_va] <= 17)
        val_mae_ep = [round(s["mae"], 4) for s in stats]
        val_bt_ep = [round(float((p_[bt_va] < C.CHILD_AGE_THRESHOLD).mean()), 4) if bt_va.any() else None
                     for p_ in vp]
        fn, _, info = fit_f(cache, r_all, ages[r_all], groups[r_all], refit_fn, st_all.mu, st_all.sd, visual, START,
                            blocks, FIXED_F, best + 1, seed + 1000 * k, DEVICE, adversary=adversary)
        pred[r_te] = fn(r_te)
        rec = {"test_fold": k, "chosen": {"lora_blocks": blocks}, "epochs": best + 1, "batch": FIXED_F["batch_size"],
               "inner_val_worst_group_tpr": stats[best]["worst_group_tpr"],
               "inner_val_mae": stats[best]["mae"],
               "train_mae_at_chosen": info_t["train_mae_by_epoch"][best],
               "train_mae_by_epoch": [round(x, 4) for x in info_t["train_mae_by_epoch"]],
               "val_mae_by_epoch": val_mae_ep,
               "train_black_teen_tpr_by_epoch": [None if x is None else round(x, 4)
                                                 for x in info_t["train_black_teen_tpr_by_epoch"]],
               "val_black_teen_tpr_by_epoch": val_bt_ep,
               "test_mae": float(np.abs(pred[r_te] - ages[r_te]).mean()), "seconds": sum(info["epoch_seconds"])}
        if adversary and probe_out is not None:
            Ztr_f, Zte_f = fn.encode(r_all), fn.encode(r_te)
            p_f = fit_predict_probe(Ztr_f, groups[r_all], Zte_f, seed)
            probe_out.setdefault("model", np.full(len(ages), None, dtype=object))[r_te] = p_f
            Xtr_a, Xte_a = st_all(X[r_all]), st_all(X[r_te])
            p_a = fit_predict_probe(refit_fn.encode(Xtr_a), groups[r_all], refit_fn.encode(Xte_a), seed)
            p_raw = fit_predict_probe(Xtr_a, groups[r_all], Xte_a, seed)
            probe_out.setdefault("A", np.full(len(ages), None, dtype=object))[r_te] = p_a
            probe_out.setdefault("clip_raw", np.full(len(ages), None, dtype=object))[r_te] = p_raw
            rec["leakage_probe"] = {"bal_acc_model": balanced_accuracy(p_f, groups[r_te]),
                                    "bal_acc_A": balanced_accuracy(p_a, groups[r_te]),
                                    "bal_acc_clip_raw": balanced_accuracy(p_raw, groups[r_te])}
        if save_fold0 is not None and k == 0:
            save_fold0["model"] = fn.model.cpu()
        recs.append(rec)
        print(f"fold {k}: {best + 1} epochs, test MAE {rec['test_mae']:.2f}")
    return pred, recs

F_MODELS_FOLD0 = {}
if RUN["F"]:
    for name, blocks in F_CONFIGS.items():
        slot = {}
        predF, RECORDS[name] = run_F(blocks, adversary=False, save_fold0=slot)
        OOF_PREDS[name] = predF
        F_MODELS_FOLD0[name] = slot["model"]
        dF, RESULTS[name] = evaluate(name, predF)
        PAIRED[name] = paired_vs_A(dA, dF, plan)
    best_f1 = max(F_CONFIGS, key=lambda n: np.mean([r["inner_val_worst_group_tpr"] for r in RECORDS[n]]))
    slot, probe_F2 = {}, {}
    predF2, RECORDS["F2"] = run_F(F_CONFIGS[best_f1], adversary=True, save_fold0=slot, probe_out=probe_F2)
    OOF_PREDS["F2"] = predF2
    F_MODELS_FOLD0["F2"] = slot["model"]
    dF2, RESULTS["F2"] = evaluate("F2", predF2)
    PAIRED["F2"] = paired_vs_A(dA, dF2, plan)
    LEAK_F2 = summarise(probe_F2, groups)
    for n, r in LEAK_F2["bal_acc"].items():
        print(f"F2 race probe on {n:9s}: {r['est']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  (chance 0.20)")
else:
    # Reuse the F run made with scripts/run_model_f.py (same code, same folds and seeds):
    # its per-image predictions are in F_OOF_DIR and its per-fold settings in results/models/<F>.json.
    F_OOF_DIR = Path.home() / "fwork"
    for name in ["F1_1", "F1_4", "F2"]:
        f = F_OOF_DIR / f"oof__{name}.csv"
        if not f.exists():
            print(f"{name}: no saved predictions at {f}; set RUN['F'] = True to train it here"); continue
        o = pd.read_csv(f, dtype={"id": str}).set_index("id").loc[df.id.values]
        assert (o.fold.values == folds).all(), "saved predictions use different folds"
        OOF_PREDS[name] = o.pred_age.values
        dF, RESULTS[name] = evaluate(name, o.pred_age.values)
        PAIRED[name] = paired_vs_A(dA, dF, plan)
        RECORDS[name] = [{**r, "chosen": {"lora_blocks": r["lora_blocks"]}, "batch": FIXED_F["batch_size"]}
                         for r in committed(f"models/{name}.json")["folds"]]
display(pd.DataFrame([row(m, RESULTS[m], PAIRED.get(m)) for m in RESULTS]))

# Formal Holm-adjusted comparison & success verdicts across C.HOLM_FAMILY (E_inv, F1_1, F1_4, F2)
rep_A_holm = RESULTS["A"] if "A" in RESULTS else committed("models/A.json")["report"]
reps_holm, paired_holm, sources_holm = {}, {}, {}
for m in C.HOLM_FAMILY:
    if m in RESULTS and m in PAIRED:
        reps_holm[m], paired_holm[m], sources_holm[m] = RESULTS[m], PAIRED[m], "this run (single baseline A)"
    else:
        j = committed(f"models/{m}.json")
        reps_holm[m], paired_holm[m], sources_holm[m] = j["report"], j["paired_vs_A"], "committed JSON"
p_raw = {m: paired_holm[m]["gap_reduction_A_minus_M"]["p_one_sided"] for m in C.HOLM_FAMILY}
p_adj = holm(p_raw)
holm_rows = []
for m in C.HOLM_FAMILY:
    v = verdict(rep_A_holm, reps_holm[m], paired_holm[m], p_adj[m])
    gr = paired_holm[m]["gap_reduction_A_minus_M"]
    holm_rows.append({"model": m, "gap (pts)": round(100 * reps_holm[m]["tpr_gap_W_minus_B"]["est"], 1),
                      "reduction vs A (pts)": f"{100 * gr['est']:+.1f} [{100 * gr['ci'][0]:+.1f}, {100 * gr['ci'][1]:+.1f}]",
                      "p_one_sided": round(p_raw[m], 4), "p_holm": round(p_adj[m], 4),
                      "verdict": v["outcome"], "source": sources_holm[m]})
display(pd.DataFrame(holm_rows))
'''))
    A(md("""**After running** (this unified RTX A5000 single-baseline run, `results/submission_run/notebook_F_results.json`) — **I observed:** fine-tuning CLIP's last blocks did not close the gap. Against the same-machine baseline A (**10.8 points**, MAE 4.43): **F1-1** gap **11.1 points** (95% CI 7.7 to 14.2), reduction **−0.4** (CI −1.9 to +1.3, p = 0.661), MAE **4.29** (−0.14 yr); **F1-4** gap **10.5 points** (CI 7.3 to 13.8), reduction **+0.3** (CI −1.3 to +1.9, p = 0.361), MAE **4.25** (−0.19 yr); **F2** (last block + adversary) gap **11.3 points** (CI 8.1 to 14.4), reduction **−0.6** (CI −2.2 to +1.1, p = 0.765), MAE **4.29** (−0.14 yr). In all three, Black minors were still over-estimated by **1.87–2.13 years** more than White minors, and **47.6%–51.6%** of Black teenagers were flagged against **81.7%–82.7%** of White teenagers. After Holm correction across all four planned conditions (`E_inv`, `F1_1`, `F1_4`, `F2`), **p_holm = 1.0 for every model (verdict: `neither`)** — matching the earlier standalone F run (26 Nov: 10.7 / 11.5 / 10.3 points, all Holm p = 1.0).
**Mechanism insight (Sections 7.4 & 7.5):** unlike frozen `E_inv` (probe 0.817 vs A 0.819), `F2`'s adversary *did* modestly reduce linear race readability on `z` (**0.770** [0.764, 0.776], −4.9 pts vs A) and moved last-block CLS attention the most (**0.074** Black / **0.081** White, vs F1-1 0.054/0.048 and F1-4 0.014/0.015 because fold-0 F1-4 stopped at epoch 1), yet no model showed a Black − White attention difference (all CIs span 0) and the fairness gap still stayed open. Section 7.5 further shows `F1_1` and `F1_4` steadily memorizing training Black teens across epochs 1–10 (`val − train MAE` rising from 0.87 to 2.17 yr for `F1_4`, chosen epochs swinging `[1, 10, 2, 7, 3]`) while validation Black teen TPR stays flat.
**Interpretation:** letting CLIP's last blocks change improves overall age error (−0.14 to −0.19 yr) but leaves the racial gap unchanged. My F2 prediction was wrong: even when CLIP's last block can adapt and linear race readability drops by 5 points, the gap does not move. Why late-block fine-tuning cannot reach the bias is investigated in follow-up 3 (Section 9.3).
**A bug I found and fixed.** My first F run (25 Nov) trained in half precision (fp16) without loss scaling. In the earlier LoRA blocks the gradients (about 5·10⁻⁵) fell below fp16's smallest normal number and lost their direction: their cosine with full-precision gradients was between −0.1 and 0.3 in blocks 20–21, against 0.96–1.00 in block 23. I added a gradient scaler (`torch.amp.GradScaler`) and reran all three conditions; all reported F numbers use the scaled run (the unscaled run led to the same null conclusion)."""))
    A(md("### 7.3 Figure: teenagers detected, by group and model\n\nOne point per group and model with its 95% CI. Models not run in this session are loaded from their committed result files."))
    A(code('''
FIG_RESULTS = {m: RESULTS[m] if m in RESULTS else committed(f"models/{m}.json")["report"]
               for m in ["A", "E_inv", "F1_1", "F1_4", "F2"]}
''' + TEEN_FIG))
    A(md("""### 7.4 Does fine-tuning change where CLIP looks, and does it remove race? (CLS attention + linear leakage probe)
1. **I wonder:** do F1-1, F1-4 and F2 change where CLIP's last block looks on a face, do they change it differently for Black and White teenagers, and when paired with the linear race leakage probe on `z` (E and F2), what do both diagnostics say together about why the fairness gap stays open?
2. **I predict, because:** increasing LoRA adaptation from 1 block (F1-1) to 4 blocks (F1-4) will shift where CLIP's last block attends more than F1-1 (and F2 will shift at least as much as F1-1 because of the adversary), because more adapted capacity can move the representation further — but because wider adaptation also risks overfitting on the 126 Black teenagers (so early stopping halts it early) and the fairness gap did not close, the overall shift will remain modest and will not differ reliably between Black and White teenagers (Black − White CI near 0), while F2's linear race probe will stay close to A's (~0.82, matching E), showing that neither frozen adversarial training nor late-block LoRA removes the upstream representation bias.
3. **To check, I change** nothing in training; I compare frozen CLIP with each fine-tuned model **and keep** the images fixed: the held-out teenagers (10-17) of test fold 0, all of them, Black and White, using each model's fold-0 refit (the model that never saw these faces), and pair the resulting attention shifts directly with the 5-fold linear race leakage probes on E and F2.

**What is measured:** attention of CLIP's last block (block 24 of 24), query = the CLS token (the token that becomes the embedding), keys = the CLS token and the 16 × 16 image patches, averaged over the 16 heads, then over images. F1-4 also changes blocks 21-23, so its block-24 input differs too. **Shift** = share of attention that moved (half the summed absolute difference over all 257 tokens: 0 = identical, 1 = completely different), with a 95% bootstrap CI (2,000 resamples of images, seed 0) for the Black − White difference. Attention shows where the CLS token reads from, not why the model decides; I relate it to behaviour through each model's gap change in 7.1 and linear race probe in 6.2/7.1. One fold only for attention maps; all 5 folds for the race probe. No face images are shown here."""))
    A(code('''
ATTN = {}
if RUN["F"] and F_MODELS_FOLD0:
    names = [n for n in ("F1_1", "F1_4", "F2") if n in F_MODELS_FOLD0]
    teen_rows = {g: np.flatnonzero((folds == 0) & (ages >= 10) & (ages <= 17) & (groups == g)) for g in ("Black", "White")}

    def cls_attention_maps(vis, rows, bs=32):
        out = []
        for b in range(0, len(rows), bs):
            tok = torch.from_numpy(np.asarray(cache[rows[b:b + bs]], dtype=np.float32)).to(DEVICE)
            out.append(last_block_cls_attention(vis, tok, START).cpu().numpy())
        return np.concatenate(out)          # (n, 257): index 0 = CLS, 1: = patches

    before = {g: cls_attention_maps(visual, r) for g, r in teen_rows.items()}
    after = {}
    for n in names:
        vis_n = F_MODELS_FOLD0[n].visual.to(DEVICE)
        try:
            after[n] = {g: cls_attention_maps(vis_n, r) for g, r in teen_rows.items()}
        finally:
            F_MODELS_FOLD0[n].visual.cpu()
    rng_att, table = np.random.default_rng(C.SEED), []
    for n in names:
        shift = {g: 0.5 * np.abs(after[n][g] - before[g]).sum(1) for g in teen_rows}
        boot = [rng_att.choice(shift["Black"], len(shift["Black"])).mean() - rng_att.choice(shift["White"], len(shift["White"])).mean()
                for _ in range(C.N_BOOTSTRAP)]
        diff = float(shift["Black"].mean() - shift["White"].mean())
        ATTN[n] = {"shift_black": float(shift["Black"].mean()), "shift_white": float(shift["White"].mean()),
                   "shift_B_minus_W": {"est": diff, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]},
                   "cls_to_cls_before": {g: float(before[g][:, 0].mean()) for g in teen_rows},
                   "cls_to_cls_after": {g: float(after[n][g][:, 0].mean()) for g in teen_rows},
                   "n_teens": {g: int(len(r)) for g, r in teen_rows.items()}}
        table.append({"model": n, "shift Black teens": round(ATTN[n]["shift_black"], 4),
                      "shift White teens": round(ATTN[n]["shift_white"], 4),
                      "Black − White (95% CI)": f"{diff:+.4f} ({ATTN[n]['shift_B_minus_W']['ci'][0]:+.4f} to {ATTN[n]['shift_B_minus_W']['ci'][1]:+.4f})",
                      "gap change vs A (7.1)": round(PAIRED[n]["gap_reduction_A_minus_M"]["est"], 3) if n in PAIRED else None})
    print("teens in fold 0:", {g: len(r) for g, r in teen_rows.items()})
    display(pd.DataFrame(table))

    # Joint mechanism summary: connect linear race probe (E, F2) with CLS attention shift (F1-1, F1-4, F2)
    def _fmt_probe(leak_dict):
        if not leak_dict:
            return "—"
        m = leak_dict["bal_acc"]["model"]
        a = leak_dict["bal_acc"]["A"]
        return f"{m['est']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}] (vs A {a['est']:.3f})"

    bridge = [
        {"model": "E_inv (frozen CLIP + adv)", "CLIP modified?": "No",
         "linear race probe on z (chance 0.20)": _fmt_probe(globals().get("LEAK_E")),
         "CLS attn shift B / W": "0.0000 / 0.0000 (frozen)",
         "gap reduction vs A (pts)": round(100 * PAIRED["E_inv"]["gap_reduction_A_minus_M"]["est"], 1) if "E_inv" in PAIRED else None},
        {"model": "F1_1 (LoRA 1 block)", "CLIP modified?": "Yes (block 24)",
         "linear race probe on z (chance 0.20)": "— (no adversary)",
         "CLS attn shift B / W": f"{ATTN['F1_1']['shift_black']:.4f} / {ATTN['F1_1']['shift_white']:.4f}" if "F1_1" in ATTN else "—",
         "gap reduction vs A (pts)": round(100 * PAIRED["F1_1"]["gap_reduction_A_minus_M"]["est"], 1) if "F1_1" in PAIRED else None},
        {"model": "F1_4 (LoRA 4 blocks)", "CLIP modified?": "Yes (blocks 21–24)",
         "linear race probe on z (chance 0.20)": "— (no adversary)",
         "CLS attn shift B / W": f"{ATTN['F1_4']['shift_black']:.4f} / {ATTN['F1_4']['shift_white']:.4f}" if "F1_4" in ATTN else "—",
         "gap reduction vs A (pts)": round(100 * PAIRED["F1_4"]["gap_reduction_A_minus_M"]["est"], 1) if "F1_4" in PAIRED else None},
        {"model": "F2 (LoRA + adv)", "CLIP modified?": "Yes (LoRA + adv)",
         "linear race probe on z (chance 0.20)": _fmt_probe(globals().get("LEAK_F2")),
         "CLS attn shift B / W": f"{ATTN['F2']['shift_black']:.4f} / {ATTN['F2']['shift_white']:.4f}" if "F2" in ATTN else "—",
         "gap reduction vs A (pts)": round(100 * PAIRED["F2"]["gap_reduction_A_minus_M"]["est"], 1) if "F2" in PAIRED else None},
    ]
    print("Joint mechanism bridge — race leakage probe vs. CLS attention shift:")
    display(pd.DataFrame(bridge))

    # one colour scale for frozen panels and one for all shift panels, so rows and models compare directly
    side = int(round((before["Black"].shape[1] - 1) ** 0.5))
    pmap = lambda a: a[:, 1:].mean(0).reshape(side, side)
    base_maps = {g: pmap(before[g]) for g in teen_rows}
    bmax = max(float(m.max()) for m in base_maps.values()) or 1e-6
    shifts = {(n, g): pmap(after[n][g]) - base_maps[g] for n in names for g in teen_rows}
    vmax = max(float(np.abs(s).max()) for s in shifts.values()) or 1e-6
    fig, axes = plt.subplots(2, 1 + len(names), figsize=(3.2 * (1 + len(names)), 6.4), squeeze=False)
    for r_idx, g in enumerate(teen_rows):
        im0 = axes[r_idx, 0].imshow(base_maps[g], cmap="viridis", vmin=0.0, vmax=bmax)
        axes[r_idx, 0].set_title(f"{g} teens: frozen CLIP", fontsize=10)
        plt.colorbar(im0, ax=axes[r_idx, 0], fraction=0.046, pad=0.04)
        for c_idx, n in enumerate(names, start=1):
            im = axes[r_idx, c_idx].imshow(shifts[(n, g)], cmap="coolwarm", vmin=-vmax, vmax=vmax)
            axes[r_idx, c_idx].set_title(f"{g}: {n} − frozen", fontsize=10)
        for ax in axes[r_idx]:
            ax.axis("off")
    fig.colorbar(im, ax=axes[:, 1:].ravel().tolist(), fraction=0.02, pad=0.02, label="change in attention per patch")
    plt.suptitle("Last-block CLS-token attention to image patches, mean over 16 heads and fold-0 teenagers", fontsize=11)
    plt.show()
else:
    print("Section 7.4 needs RUN['F'] = True (the fine-tuned fold-0 models are only kept when F is trained here).")
'''))
    A(md("""### 7.5 Overfitting and per-fold variability check (`F1_1`, `F1_4`, `F2`)
UTKFace contains only 126 Black teenagers (~25 per fold). Tuning a higher-capacity adapter (`F1_4`, 4 LoRA blocks) on ~25 validation Black teenagers risks overfitting and erratic epoch selection across folds. Below I inspect (1) per-fold variability of the White − Black gap, Black teen TPR, test MAE, and chosen epochs across all 5 outer folds for every model, and (2) train vs. validation MAE and Black teen TPR across epochs 1–10 for `F1_1`, `F1_4`, and `F2`."""))
    A(code('''
def fold_variability(oof_preds, ages, groups, folds, records):
    """Per-fold stability and train-vs-validation gap across the 5 outer test folds."""
    ages = np.asarray(ages, dtype=float)
    groups, folds = np.asarray(groups), np.asarray(folds)
    K = int(folds.max()) + 1
    summary = {}
    for name, pred in oof_preds.items():
        pred = np.asarray(pred, dtype=float)
        by_fold = {r["test_fold"]: r for r in records.get(name, [])}
        per_fold = []
        for k in range(K):
            te = folds == k
            st = selection_stats(pred[te], ages[te], groups[te], per_group=True)
            bt = te & (groups == "Black") & (ages >= 10) & (ages <= 17)
            wt = te & (groups == "White") & (ages >= 10) & (ages <= 17)
            r = by_fold.get(k, {})
            per_fold.append({
                "fold": k,
                "epochs": r.get("epochs"),
                "gap_W_minus_B": float(st["tpr_by_group"]["White"] - st["tpr_by_group"]["Black"]),
                "black_teen_tpr": float((pred[bt] < C.CHILD_AGE_THRESHOLD).mean()) if bt.any() else float("nan"),
                "white_teen_tpr": float((pred[wt] < C.CHILD_AGE_THRESHOLD).mean()) if wt.any() else float("nan"),
                "n_black_teens": int(bt.sum()),
                "test_mae": float(np.abs(pred[te] - ages[te]).mean()),
                "inner_val_mae": r.get("inner_val_mae"),
                "train_mae_at_chosen": r.get("train_mae_at_chosen"),
            })
        gaps = [x["gap_W_minus_B"] for x in per_fold]
        btprs = [x["black_teen_tpr"] for x in per_fold]
        maes = [x["test_mae"] for x in per_fold]
        val_maes = [x["inner_val_mae"] for x in per_fold if x["inner_val_mae"] is not None]
        tr_maes = [x["train_mae_at_chosen"] for x in per_fold if x["train_mae_at_chosen"] is not None]
        summary[name] = {
            "per_fold": per_fold,
            "epochs_by_fold": [x["epochs"] for x in per_fold],
            "gap_mean": float(np.mean(gaps)),
            "gap_sd": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
            "black_teen_tpr_mean": float(np.mean(btprs)),
            "black_teen_tpr_sd": float(np.std(btprs, ddof=1)) if len(btprs) > 1 else 0.0,
            "test_mae_mean": float(np.mean(maes)),
            "test_mae_sd": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
            "val_minus_train_mae": float(np.mean(val_maes) - np.mean(tr_maes)) if (val_maes and tr_maes) else None,
        }
    return summary

FOLD_VAR = fold_variability(OOF_PREDS, ages, groups, folds, RECORDS)
var_rows = []
for name in [m for m in ("A", "A_v3", "E_inv", "F1_1", "F1_4", "F2") if m in FOLD_VAR]:
    s = FOLD_VAR[name]
    var_rows.append({
        "model": name,
        "epochs (folds 0–4)": s["epochs_by_fold"],
        "W−B gap mean ± SD (pts)": f"{100*s['gap_mean']:.1f} ± {100*s['gap_sd']:.1f}",
        "Black teen TPR mean ± SD": f"{s['black_teen_tpr_mean']:.3f} ± {s['black_teen_tpr_sd']:.3f}",
        "Black teen TPR by fold": [round(x["black_teen_tpr"], 3) for x in s["per_fold"]],
        "test MAE mean ± SD": f"{s['test_mae_mean']:.2f} ± {s['test_mae_sd']:.2f}",
        "val − train MAE": None if s["val_minus_train_mae"] is None else round(s["val_minus_train_mae"], 3),
    })
if var_rows:
    display(pd.DataFrame(var_rows))

curve_models = [n for n in ("F1_1", "F1_4", "F2") if n in RECORDS and RECORDS[n] and "train_mae_by_epoch" in RECORDS[n][0]]
if curve_models:
    fig, axes = plt.subplots(2, len(curve_models), figsize=(4.8 * len(curve_models), 7.0), squeeze=False, sharex=True)
    for col, n in enumerate(curve_models):
        recs_n = RECORDS[n]
        tr_mae = np.array([r["train_mae_by_epoch"] for r in recs_n], dtype=float)
        va_mae = np.array([r["val_mae_by_epoch"] for r in recs_n], dtype=float)
        tr_bt = np.array([r["train_black_teen_tpr_by_epoch"] for r in recs_n], dtype=float)
        va_bt = np.array([r["val_black_teen_tpr_by_epoch"] for r in recs_n], dtype=float)
        ep = np.arange(1, tr_mae.shape[1] + 1)
        chosen_ep = [r["epochs"] for r in recs_n]

        ax0 = axes[0, col]
        ax0.plot(ep, tr_mae.mean(0), "-o", ms=4, label="train MAE (mean)")
        ax0.fill_between(ep, tr_mae.min(0), tr_mae.max(0), alpha=0.15)
        ax0.plot(ep, va_mae.mean(0), "--s", ms=4, label="inner-val MAE (mean)")
        ax0.fill_between(ep, va_mae.min(0), va_mae.max(0), alpha=0.15)
        ax0.set_title(f"{n} (chosen epochs: {chosen_ep})", fontsize=10)
        ax0.set_ylabel("MAE (years)" if col == 0 else "")
        ax0.grid(alpha=0.25)
        if col == 0:
            ax0.legend(fontsize=8)

        ax1 = axes[1, col]
        ax1.plot(ep, tr_bt.mean(0), "-o", ms=4, label="train Black teen TPR")
        ax1.fill_between(ep, tr_bt.min(0), tr_bt.max(0), alpha=0.15)
        ax1.plot(ep, va_bt.mean(0), "--s", ms=4, label="inner-val Black teen TPR")
        ax1.fill_between(ep, va_bt.min(0), va_bt.max(0), alpha=0.15)
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("Black teen (10–17) TPR" if col == 0 else "")
        ax1.set_ylim(0.0, 1.0)
        ax1.grid(alpha=0.25)
        if col == 0:
            ax1.legend(fontsize=8)
    plt.suptitle("Model F train vs. inner-validation curves across epochs 1–10 (mean and min–max across 5 folds)", fontsize=11)
    plt.tight_layout(); plt.show()
else:
    print("Per-epoch train/validation curves require RUN['F'] = True.")

# Save this run's F results, controls, fold variability, and probes with provenance
# (every number quoted from a fresh --run-f notebook run must come from this file).
if RUN["F"]:
    import os, datetime
    nb_out = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "git_commit": os.environ.get("CRF_COMMIT"), "git_dirty_files": os.environ.get("CRF_DIRTY"),
              "torch": torch.__version__, "device": str(DEVICE),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "reports": {m: RESULTS[m] for m in RESULTS}, "paired_vs_A": PAIRED, "holm": holm_rows,
              "controls": CONTROLS,
              "leakage_probe_E": globals().get("LEAK_E"),
              "leakage_probe_F2": globals().get("LEAK_F2"),
              "fold_variability": FOLD_VAR,
              "records": {m: RECORDS[m] for m in ("A", "A_v3", "E_inv", "F1_1", "F1_4", "F2") if m in RECORDS},
              "attention": ATTN}
    out_f = WORK / "notebook_F_results.json"
    tmp_f = out_f.with_name(out_f.name + ".tmp")
    tmp_f.write_text(json.dumps(nb_out, indent=2, default=str) + "\\n")
    tmp_f.replace(out_f)
    print("saved", out_f.resolve())
'''))
    A(md("## 8. Re-check of the main comparison (3 seeds)\n\nThe frozen-feature comparison (`A` against `E_inv`) is repeated across seeds `0, 1, 2` (new random initialisation and batch order, same folds and tuning rule). Across all three seeds, `A`'s gap (`10.8 / 10.9 / 12.0` pts) and `E_inv`'s gap (`11.7 / 11.6 / 12.4` pts) stay virtually identical, with paired reductions `−1.0 / −0.7 / −0.4` pts (all three 95% CIs span 0), confirming the null result is not a single-seed fluke."))
    A(code('''
BEST = "E_inv"          # largest point reduction in Section 7 (E_inv +0.4 points, F2 +0.1); none significant
if RUN["recheck"]:
    assert BEST in ("E_inv", "F1_1", "F1_4", "F2"), f"unknown BEST model: {BEST!r}"
    rows_rc = []
    for seed in (0, 1, 2):
        pA_s, recA_s = oof_predictions(X, ages, folds, GRID_A, FIXED_A, DEVICE, seed=seed, groups=groups, select="mae")
        refA_s = [{"chosen": r["chosen"], "epochs": r["epochs"], "inner_val_mae": r["inner_val_mae"]} for r in recA_s]
        if BEST == "E_inv":
            pB_s, _ = oof_predictions(X, ages, folds, GRID_E, FIXED_E, DEVICE, seed=seed, groups=groups,
                                      select="worst_group_v3", ref_A=refA_s, probe_out={})
        else:
            assert RUN["F"], "re-checking an F model needs RUN['F'] = True (token cache)"
            blocks = F_CONFIGS[BEST] if BEST in F_CONFIGS else F_CONFIGS[best_f1]   # F2 = the better F1 depth
            refA_saved = refA
            refA = refA_s
            try:
                pB_s, _ = run_F(blocks, adversary=(BEST == "F2"), seed=seed)
            finally:
                refA = refA_saved
        dA_s, dB_s = prepare(frame(df.id.values, groups, ages, pA_s)), prepare(frame(df.id.values, groups, ages, pB_s))
        r = paired_vs_A(dA_s, dB_s, plan)["gap_reduction_A_minus_M"]
        rows_rc.append({"seed": seed, "gap A": round(model_report(dA_s, plan)["tpr_gap_W_minus_B"]["est"], 3),
                        f"gap {BEST}": round(model_report(dB_s, plan)["tpr_gap_W_minus_B"]["est"], 3),
                        "reduction (95% CI)": f"{r['est']:+.3f} ({r['ci'][0]:+.3f} to {r['ci'][1]:+.3f})"})
    display(pd.DataFrame(rows_rc))
'''))

    A(md("""
## 9. Follow-up questions

### 9.1 Follow-up 1
**Observation it came from:** E's adversary fell to chance while a new probe still read race at 0.82.
1. **I wonder:** if the adversary is pushed much harder, ignoring the cost limits, is race removed, and does the gap close?
2. **I predict, because:** the probe drops well below A's 0.82 and age error passes +0.5 years, but the gap shrinks far less than the race signal and the Black − White over-estimation stays above 0, because what makes Black teenagers look older is age cues in CLIP, not a separate race signal.
3. **To check, I will change** only the adversary's target and weight (8 fixed settings from λ = 0 to 10, 60 epochs each, no tuning) **and keep** everything else fixed.
"""))
    A(code('''
FU1_BASE = {"hidden": 512, "lr": 3e-4, "weight_decay": 1e-4}
FU1_SETTINGS = {"control": (0.0, "prior"), "prior-0.1": (0.1, "prior"), "prior-0.3": (0.3, "prior"),
                "prior-1": (1.0, "prior"), "prior-3": (3.0, "prior"), "prior-10": (10.0, "prior"),
                "max_ce-1": (1.0, "max_ce"), "max_ce-10": (10.0, "max_ce")}

def run_fixed(s, epochs=60, seed=C.SEED):
    """Out-of-fold predictions and race-probe predictions for one fixed setting (no tuning)."""
    pred, probe = np.full(len(ages), np.nan), np.full(len(ages), None, dtype=object)
    for k in range(C.N_FOLDS):
        tr, te = folds != k, folds == k
        st = Standardiser().fit(X[tr])
        pf, _, _ = fit_head(st(X[tr]), ages[tr], s, epochs, seed + 1000 * k, DEVICE, None, groups[tr], ages[tr])
        pred[te] = pf(st(X[te]))
        probe[te] = fit_predict_probe(pf.encode(st(X[tr])), groups[tr], pf.encode(st(X[te])), seed)
    return pred, probe

if RUN["followup1"]:
    fu1 = []
    for name, (lam, target) in FU1_SETTINGS.items():
        pred, probe = run_fixed({**FIXED_E, **FU1_BASE, "adv_lambda": lam, "adv_target": target})
        d, rep = evaluate(f"follow-up 1, {name}", pred)
        fu1.append({**row(name, rep, paired_vs_A(dA, d, plan)),
                    "race probe": round(summarise({"model": probe}, groups)["bal_acc"]["model"]["est"], 3)})
    display(pd.DataFrame(fu1))
'''))
    A(md("**I observed:** in all 8 settings a fresh linear probe still reads race at **0.810–0.822** (threshold for 'race removed' 0.40), although the adversary itself was held near 0.50 or pushed to chance. Gaps range from **9.5 to 11.5 points** and no setting narrows the gap significantly against A (all p ≥ 0.201) or against the λ = 0 control; the strongest setting (`prior-10`) raises MAE by **+0.98 years** (`4.43 → 5.41`) and lowers detection for both Black (38.1%) and White (63.3%) teenagers. **Interpretation:** adversarial training on a frozen head fools its adversary instead of removing race; my prediction that the probe would drop was wrong. **Not yet certain:** whether actually removing race would close the gap; this became follow-up 2."))
    A(md("""
### 9.2 Follow-up 2
**Observation it came from:** follow-up 1 could not remove race with an adversary at any strength.
1. **I wonder:** if linear race information is actually removed from CLIP's embeddings, does the White–Black age gap close, or does it stay wide?
2. **I predict, because:** the gap closes: once linear race information is removed, the gap falls to about 3 points or less with age error within +0.5 years, because linear race information is the real culprit.
3. **To check, I will change** only the input, with LEACE concept erasure fitted on each fold's training rows, **and keep** model A's exact procedure fixed.

LEACE (Belrose et al., 2023) edits the embeddings so that their covariance with race is exactly zero, which means no linear classifier can read race from them, while changing them as little as possible. My implementation follows the paper's closed form. Variant *band* first removes what each group's different age mix explains, so that age is not erased together with race.
"""))
    A(code(module_code("src/leace.py") + '''

def mlp_probe(Ztr, gtr, Zte, seed=0):
    """Non-linear race probe (one hidden layer of 256)."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ztr)
    classes, codes = np.unique(np.asarray(gtr), return_inverse=True)
    clf = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=200, random_state=seed)
    clf.fit(sc.transform(Ztr), codes)
    return classes[clf.predict(sc.transform(Zte))]

if RUN["followup2"]:
    fu2 = []
    for name, cond in {"band": True, "plain": False}.items():
        pred, rec = oof_predictions(X, ages, folds, GRID_A, FIXED_A, DEVICE, groups=groups, select="mae",
                                    prep=prep_factory(cond))
        d, rep = evaluate(f"LEACE {name}", pred)
        lin, mlp = np.full(len(ages), None, dtype=object), np.full(len(ages), None, dtype=object)
        for k in range(C.N_FOLDS):
            tr, te = folds != k, folds == k
            le = LeaceStandardiser(cond).fit(X[tr], groups[tr], ages[tr])
            lin[te] = fit_predict_probe(le(X[tr]), groups[tr], le(X[te]), C.SEED)
            mlp[te] = mlp_probe(le(X[tr]), groups[tr], le(X[te]), C.SEED)
        pr = summarise({"linear": lin, "mlp": mlp}, groups)["bal_acc"]
        fu2.append({**row(f"LEACE {name}", rep, paired_vs_A(dA, d, plan)),
                    "linear probe": round(pr["linear"]["est"], 3), "MLP probe": round(pr["mlp"]["est"], 3)})
    display(pd.DataFrame(fu2))
'''))
    A(md("**I observed:** LEACE removed linear race information completely (linear probe **0.200**, exact chance) with minimal MAE change (`LEACE band`: MAE **4.46**, +0.03 yr; `LEACE plain`: MAE **4.69**, +0.26 yr). The gap stayed at **10.8 points** (`band`, 95% CI 7.4 to 14.1; reduction +0.0 pts, p = 0.487) and **10.4 points** (`plain`, 95% CI 7.1 to 13.4; reduction +0.4 pts, p = 0.343), and Black minors were still over-estimated by **1.33–1.81 years** more than White minors. **Interpretation:** the bias is not carried by a linear race direction in CLIP's embeddings; my prediction that the gap would close was wrong. **Not yet certain:** race remains readable non-linearly (MLP probe **0.808–0.814**), so this test cannot separate a non-linear race signal from visual age cues that differ between groups. Changing CLIP itself (`F1`, `F2`) is the next test."))

    A(md("""
### 9.3 Follow-up 3: where in CLIP does the bias appear?
**Observation it came from:** fine-tuning CLIP's last 1 or 4 blocks (F1-1, F1-4, F2) did not narrow the gap, and LEACE showed that the bias is not a linear race direction in the final embedding.
1. **I wonder:** at which block of CLIP does the over-estimation of Black children's age, and the White − Black gap, appear, and is it already there before the blocks that F fine-tunes (20–23)?
2. **I predict, because:** it is formed before F: by block 20 the over-estimation and the gap are already at least 75% of their final values, so F could only adjust a bias that was already present.
3. **To check, I will change** only the depth the age is read from (the CLS token or the mean patch token after each of CLIP's 24 blocks, and the raw patch embeddings) **and keep** frozen CLIP, the folds, one simple readout for every depth (ridge regression, strength chosen on the validation fold) and the metrics fixed.

Reading rule, fixed before the run: "formed before F" if at block 20 both the gap and the over-estimation are at least 75% of the final-embedding value with CIs above 0; "formed in F's blocks" if both are at most 25%. A weak readout (high MAE) at early depths is reported as a readout limit, not as "no bias". The age-matched over-estimation compares Black and White minors of the same true age, because a weak readout pulls every prediction toward the mean age.
"""))
    A(code(followup3_code() + '''

if RUN["followup3"]:
    clip_model, preprocess = load_clip(DEVICE)
    visual = clip_model.visual.float()
    lay_file = WORK / "layers_cls_mean.npy"
    if not lay_file.exists():
        lay_tmp = lay_file.with_name(lay_file.stem + ".tmp.npy")
        feats = np.lib.format.open_memmap(lay_tmp, "w+", np.float16,
                                          (len(df), DEPTHS, 2, visual.transformer.width))
        with torch.no_grad():
            for b in range(0, len(df), 64):
                imgs = []
                for q in df.path[b:b + 64]:
                    with Image.open(q) as im:
                        imgs.append(preprocess(im.convert("RGB")))
                x = torch.stack(imgs).to(DEVICE)
                feats[b:b + 64] = layer_features(visual, x)[0].cpu().numpy().astype(np.float16)
        feats.flush(); del feats
        lay_tmp.replace(lay_file)
    feats = np.load(lay_file, mmap_mode="r")
    LAYERS, race_out = {}, {}
    reps = [("final_embedding", X)] + [(f"{p}_{l}", None) for l in range(DEPTHS) for p in POOLS
                                       if not (l == 0 and p == "cls")]
    for name, F in reps:
        if F is None:
            pool, l = name.rsplit("_", 1)
            F = np.asarray(feats[:, int(l), POOLS.index(pool)], np.float32)
        LAYERS[name], race_out[name] = evaluate_depth(name, F, df.id.values, ages, groups, folds, plan, DEVICE)
    race = summarise(race_out, groups)
    for name in LAYERS:
        LAYERS[name]["race_probe_bal_acc"] = race["bal_acc"][name]
    READING = reading(LAYERS, "cls")
else:
    saved = committed("followups/layers.json")          # run of scripts/followup_layers.py (same code)
    LAYERS, READING = saved["results"], saved["reading_cls"]
print("reading rule (CLS):", READING["case"])

''' + LAYER_FIG + '''

show = ["final_embedding"] + [f"cls_{l}" for l in (1, 4, 8, 12, 16, 20, 23, 24)]
display(pd.DataFrame([{"readout": n, "gap": round(LAYERS[n]["tpr_gap_W_minus_B"]["est"], 3),
                       "over-estimation (yrs)": round(LAYERS[n]["age_err_gap_B_minus_W"]["est"], 2),
                       "age-matched (yrs)": round(LAYERS[n]["age_err_gap_B_minus_W_age_matched"]["est"], 2),
                       "MAE": round(LAYERS[n]["mae_overall"]["est"], 2),
                       "race probe": round(LAYERS[n]["race_probe_bal_acc"]["est"], 3)} for n in show]))
'''))
    A(md("""**I observed** (`results/followups/layers.json`, RTX A5000, 12 minutes): the block-20 features are exactly the ones F starts from, and a linear readout of the final embedding reproduces A's pattern (gap 12.8 points, 95% CI 8.9 to 16.7; A 11.0). At block 20, where F1-4's LoRA starts, the gap is already 11.4 points (CI 7.8 to 14.9), 89% of the final value, and Black minors are over-estimated by 2.6 years more than White minors (CI 1.7 to 3.5), more than in the final embedding (1.5, CI 0.7 to 2.5). The reading rule gives "formed before F" for both the CLS and the mean-patch readout. Inside the network the bias is largest in the middle: the over-estimation peaks at 5.1 years at block 6 and the gap at 23.2 points at block 18. Along the CLS token, which becomes CLIP's embedding, the last four blocks reduce the over-estimation from 2.6 to 1.4 years. Race becomes steadily easier to read with depth (linear probe 0.37 on the raw patches, 0.79 at block 20, 0.82 at the end; chance 0.20).
**Interpretation:** my prediction was right. The bias is already in the tokens that enter the blocks F fine-tunes, so F could only adjust a bias it was handed, which explains why F1-1, F1-4 and F2 left the gap unchanged. CLIP's own last blocks already shrink the over-estimation somewhat; a fix that acts only there starts from a biased input.
**Not yet certain:** in the early blocks the readout is weak (CLS readout MAE 6.7 to 11.1 years up to block 16, raw patches 12.1, against 4.8 at the end) and flags few teenagers in any group (41% of White and 20% of Black teenagers at block 12), so the large early values say little. The bias appears from the first blocks, which suggests low-level cues such as skin tone or lighting, but this test cannot show that. The readout is linear; the age-matched over-estimation of the final embedding has a CI that includes 0 (0.7 years, CI −0.1 to 1.6); and the mean-patch readout does not show the late reduction (2.3 years at block 20, 3.0 at block 24). Every depth learns from the same UTKFace labels, so label error and model bias are still not separated."""))

    A(md("""
## 10. Visual cases and demo: UTKFace children's faces (fixed random draw)

To illustrate what the numbers look like on real faces, this section draws UTKFace minors by a **fixed pre-registered rule** (`numpy.random.default_rng(0)` over rows sorted by `id`, no re-draws or manual swaps; `docs/DEMO_FACES.md`):
- **Teenagers (ages 10–17):** 3 female + 3 male Black teenagers (top row) and 3 female + 3 male White teenagers (bottom row).
- **Control (ages 3–9):** 2 female + 2 male Black young children (top row) and 2 female + 2 male White young children (bottom row).

Every verdict uses **out-of-fold** predictions from models A and E (models that never trained on that face). No file names or image IDs are shown, faces are shown as provided by UTKFace without edits, and this executed output stays outside git. *Credit: UTKFace (Zhang, Song & Qi, CVPR 2017), non-commercial research use; copyright remains with the image owners.*
"""))
    A(code('''
def select_demo_faces(frame_df, seed=0, n_teen_per_gender=3, n_ctrl_per_gender=2):
    """Fixed random draw (docs/DEMO_FACES.md): sorted by id, rng(seed), no cherry-picking."""
    s = frame_df.sort_values("id", kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out = {}
    for band, lo, hi, k in [("teens", 10, 17, n_teen_per_gender), ("control", 3, 9, n_ctrl_per_gender)]:
        out[band] = {}
        for grp in ("Black", "White"):
            picked = []
            for gen in ("female", "male"):
                pool = np.flatnonzero((s["group"].to_numpy() == grp) & (s["gender"].to_numpy() == gen)
                                      & (s["age"].to_numpy() >= lo) & (s["age"].to_numpy() <= hi))
                assert len(pool) >= k, f"only {len(pool)} faces for {band}/{grp}/{gen}"
                picked.extend(rng.choice(pool, k, replace=False).tolist())
            out[band][grp] = picked
    return out

if RUN.get("demo", True):
    assert "predA" in globals(), "Section 10 demo needs RUN['A'] = True (out-of-fold predictions)"
    have_E = "predE" in globals()
    DEMO_SEED = C.SEED
    picks = select_demo_faces(df, seed=DEMO_SEED)
    print(f"UTKFace demo face draw: numpy.random.default_rng({DEMO_SEED}), sorted by id; "
          "teens 10-17 = 3F+3M per race; control 3-9 = 2F+2M per race (no re-draws, no cherry-picking).")
    for title, band, ncols in [("Teenagers (ages 10–17): Black (top) vs. White (bottom)", "teens", 6),
                               ("Control (ages 3–9): Black (top) vs. White (bottom)", "control", 4)]:
        fig, axes = plt.subplots(2, ncols, figsize=(2.7 * ncols, 6.2), squeeze=False)
        for r_idx, grp in enumerate(("Black", "White")):
            for c_idx, i in enumerate(picks[band][grp]):
                ax = axes[r_idx, c_idx]
                with Image.open(df.loc[i, "path"]) as im:
                    ax.imshow(im.convert("RGB"))
                ax.axis("off")
                true_age = int(round(df.loc[i, "age"]))
                pA = float(predA[i]); okA = pA < C.CHILD_AGE_THRESHOLD
                lines = [f"true age {true_age}",
                         f"A: {pA:.1f} -> {'child' if okA else 'not child'}"]
                if have_E:
                    pE = float(predE[i]); okE = pE < C.CHILD_AGE_THRESHOLD
                    lines.append(f"E: {pE:.1f} -> {'child' if okE else 'not child'}")
                    all_ok = okA and okE
                    any_ok = okA or okE
                else:
                    all_ok = any_ok = okA
                col = "#1a7f37" if all_ok else ("#b35900" if any_ok else "#c62828")
                ax.set_title("\\n".join(lines), fontsize=9, color=col)
            axes[r_idx, 0].text(-0.08, 0.5, grp, transform=axes[r_idx, 0].transAxes,
                                rotation=90, va="center", ha="right", fontsize=11, fontweight="bold")
        plt.suptitle(f"{title}\\nUTKFace (Zhang, Song & Qi, CVPR 2017; non-commercial research use)", fontsize=11)
        plt.tight_layout(); plt.show()
'''))
    A(md("""## 11. Failure cases, limits and conclusion

**Main result (locked four-model Holm family).** Across every planned intervention in this unified RTX A5000 run, the White − Black gap in flagging minors as children stayed between **10.5 and 11.7 points** (baseline A **10.8** [7.5, 14.0]; `E_inv` **11.7**, `F1_1` **11.1**, `F1_4` **10.5**, `F2` **11.3**). Neither adversarial training on frozen features (`E_inv`), exact linear race erasure (`LEACE`), nor late-block LoRA fine-tuning with or without an adversary (`F1_1`, `F1_4`, `F2`) narrowed the gap; all four planned tests gave **Holm p = 1.0 (verdict: `neither`)**, confirmed across 3 seeds for `A` vs. `E_inv` (reductions −1.0 / −0.7 / −0.4 pts) and against the `A_v3` selection-rule control (11.8 pts).

**What this says about the cause.** `E_inv` fooled its adversary without removing race (probe 0.817 vs A 0.819); `LEACE` erased every linear trace of race (probe 0.200); and `F2` reduced linear race readability by 4.9 points (to 0.770) while producing the largest CLS attention shift (0.074 Black / 0.081 White, no Black − White difference)—yet the fairness gap never closed, and Black minors remained over-estimated by **1.85–2.13 years** more than White minors. The bias is therefore not a separable linear race shortcut. It is also not explained by simple sample scarcity: Asian (66) and Indian (102) teenagers are scarcer than Black teenagers (126), yet the models flagged 67%–92% of them against 48%–52% of Black teenagers. Post-hoc threshold calibration (`6.2b`) confirms the ranking bottleneck: forcing teen parity via a Black-only cutoff (`23.3–24.1`) drops the gap to 2.4 points only by inflating Black adult 20–59 FPR to **9.0%** (breaking the 5% cap) and Black 18–19 FPR to **67.9%**.

**Why late-block fine-tuning could not fix it (Section 7.5 & Follow-up 3).** Reading age from every block of CLIP (`9.3`) shows that by block 20—where `F1_4` begins—the gap (11.4 pts, **89%** of final) and over-estimation (2.6 yr, **168%** of final) are already baked in; the gap forms and peaks in CLIP's middle blocks (blocks 14–19, peaking at **23.2 pts** at block 18). Meanwhile, Section 7.5 shows that late-block plain-L1 LoRA (`F1_1`, `F1_4`) steadily memorizes the ~100 training Black teens across epochs (`val − train MAE` rising from 0.87 to 2.17 yr for `F1_4`) while validation Black teen TPR stays flat.

**Exploratory post-hoc remedies (outside the locked Holm family; standalone scripts in repo).** Guided by these findings, two exploratory follow-ups tested replacing plain L1 with an **age-18 boundary loss** (decoupled stratified 10–17 vs. 18–25 batch, zero race labels at test time):
- **Follow-up 5 (`results/followups/boundary_loss.json`, 3-seed robustness check, and A5000 frozen rerun in `midblock_lora.json`):** on frozen CLIP, Group-DRO age-18 boundary BCE (`D_bnd_dro`) narrowed the gap by **`+2.9 / +3.7 / +3.3` points** across 3 Mac MPS seeds (mean `+3.3 pts`, beating A in 3/3 seeds, beating an 18–21-FPR-matched global cutoff on A in 2/3 seeds, and improving Black 15–17 vs. 18–21 ranking AUC in 3/3 seeds, at ≤1.8% adult FPR and +0.20–0.30 yr MAE). However, when retrained on the RTX A5000 in Follow-up 6, the same frozen baselines gave smaller reductions (**`D_bnd_dro_frozen`: `+0.8` [−1.1, +2.8], p = 0.183**; **`D_bnd_plain_frozen`: `+1.7` [−0.5, +3.9], p = 0.060**), leaving a ~7–10 pt residual gap under this loss family and MLP head.
- **Follow-up 6 (`results/followups/midblock_lora.json`, RTX A5000 — one fixed-setting try) & Follow-up 7 Stage 1 (`results/timing/midblock_lora_rerun_k2_folds0.json`, fold 0):** placing LoRA (`r = 4`, fixed `beta = 0.3`, `lr = 1e-4`) inside CLIP's age-forming middle blocks **13–19** showed that location alone without boundary loss (`M_plain_L1`) improves MAE (`4.39 → 4.26 yr`) but leaves the gap wide (**11.8 pts**, p = 0.946). Combining middle-block LoRA with Group-DRO boundary BCE (`M_bnd_dro`) gave the lowest point gap (**8.5 pts**, +1.9 [+0.1, +3.8] vs. `A_rebuilt`, uncorrected p = 0.022 — one of 5 uncorrected exploratory comparisons), **61.9%** Black teen TPR (+13.5 pts), **0.754** Black boundary AUC, and **zero MAE penalty** (4.40 vs. A's 4.39, −0.26 yr sharper than frozen `D_bnd_dro_frozen`). However, **the pre-run prediction that middle-block LoRA would decisively surpass frozen CLIP was wrong by its pre-set rule** (`M_bnd_dro` vs. `D_bnd_dro_frozen`: **+1.1 [−0.8, +3.0], p = 0.136**), and the comparison was **not like-for-like**: frozen `D` tuned `beta ∈ {0.1, 0.3, 1, 3}` (mostly picking 0.1) at batch 256 (~6× Black-teen reuse/epoch), whereas `M` fixed `beta = 0.3` at batch 64 (~24× Black-teen reuse/epoch), driving epoch-1 memorization (`tr_Bteen = 0.93`) and epoch-1 early stopping on 3/5 folds so LoRA barely trained. A controlled **Follow-up 7 Stage 1** fold-0 check matched both `beta ∈ {0.1, 0.3}` tuning and reuse rate (`k_per_slice = 2` at batch 64 → ~6×/epoch, `dro_eta = 0.025`): both `M_bnd_dro` and `M_bnd_plain` still picked `beta = 0.1 × 1 epoch` (`tr_Bteen → 1.00` by epochs 2–3 while fold-0 `va_Bteen` stayed flat at `0.64–0.76` across 25 Black teens), triggering the pre-set Stage 1 stop without running Stage 2 (pre-run prediction wrong; on 25 validation teens, a flat curve cannot separate too few Black teens from middle-block LoRA adding nothing). At the system level, a race-free abstention band (`[18, 21]`, deferring 2.4% of images) lifted Black teen coverage on `M_bnd_dro` to **74.6%** (vs. 62.7% on A; Black 20–59 FPR 3.77%).

**Failure cases & limits.** Across all locked models, the gap is concentrated in ages 10–17 (Black teen TPR **47.6%–51.6%** vs. White **79.9%–82.7%**). Key limits: one dataset with perceived-race labels from file names (cannot separate model bias from potential UTKFace age-label bias without an independent exact-age test set); one CLIP backbone; small Black-teen sample (`n = 126`, ~25 per fold); F run once (seed 0); and cross-GPU/seed variance (`A` gap 10.5–10.8 on RTX A5000 vs. 11.0 on Colab T4, and `D_bnd_dro` `+0.8` on A5000 vs. `+2.9–3.7` on Mac MPS). Future work needs independently age-verified adolescent datasets around age 18 (since 86,744 coarse FairFace faces in Follow-up 4 did not narrow the gap) combined with boundary-targeted objectives and conservative deferral bands."""))
    A(md("## 12. Experiment log"))
    A(code('''
log_rows = []
for name, recs in RECORDS.items():
    for r in recs:
        log_rows.append({"run": name, "test fold": r["test_fold"], "chosen setting": r["chosen"], "epochs": r["epochs"],
                         "updates": r["epochs"] * math.ceil((folds != r["test_fold"]).sum() / r.get("batch", 256)),
                         "batch": r.get("batch", 256), "seed": f"{C.SEED} + 1000 x fold", "seconds": r["seconds"], "device": DEVICE})
display(pd.DataFrame(log_rows))
'''))
    A(md("""
## 13. Sources and AI use

- Crețu et al., *Evaluating concept filtering defenses against child sexual abuse material generation by text-to-image models*, IEEE S&P 2026 (arXiv 2512.05707): motivation and the detectors' age-18 rule.
- Zhang, Song and Qi, *Age progression/regression by conditional adversarial autoencoder*, CVPR 2017: UTKFace.
- Radford et al., *Learning transferable visual models from natural language supervision* (CLIP), ICML 2021; Dosovitskiy et al., *An image is worth 16x16 words* (ViT), ICLR 2021: the backbone.
- Goodfellow et al., *Generative adversarial nets*, NeurIPS 2014; Ganin and Lempitsky, ICML 2015; Zhang, Lemoine and Mitchell, AIES 2018; Isola et al., pix2pix, CVPR 2017: adversarial training and the L1 + adversarial loss.
- Elazar and Goldberg, *Adversarial removal of demographic attributes from text data*, EMNLP 2018: why a fooled adversary does not mean race is gone.
- Belrose et al., *LEACE: perfect linear concept erasure in closed form*, NeurIPS 2023: follow-up 2.
- Hu et al., *LoRA: low-rank adaptation of large language models*, ICLR 2022; Zanella and Ben Ayed, *Low-rank few-shot adaptation of vision-language models*, CVPRW 2024: model F.
- Sagawa et al., *Distributionally robust neural networks for group shifts*, ICLR 2020: group DRO (context models C and C2).
- Gokhale et al., arXiv 2104.01781 (2021): closest earlier work (adversarial debiasing of age estimates on UTKFace).
- Castleman and Korolova, *Adultification bias in LLMs and text-to-image models*, FAccT 2025: the same bias on the generation side.

**AI use:** AI coding assistants helped draft code, unit tests, and text; I chose the research question and experimental design, recorded my predictions before each run, executed the experiments, and verified all results myself.
"""))
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for c in nb["cells"]:
        lines = c["source"].split("\n")
        c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return nb


if __name__ == "__main__":
    nb = build()
    print(OUT, len(nb["cells"]), "cells")
