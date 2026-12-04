"""Follow-up 6 (Exploratory Remedy, Step 2): Middle-Block LoRA (Blocks 13-19)
+ Age-18 Boundary Loss on CLIP ViT-L/14.

Plan, intuition, and pre-run reading rules: docs/FOLLOWUP_MIDBLOCK_LORA.md.

  python scripts/followup_midblock_lora.py --work /path/with/20GB --configs M_plain_L1,M_bnd_plain,M_bnd_dro
  python scripts/followup_midblock_lora.py --work ... --configs M_bnd_plain --folds 0   # time 1 fold first
  python scripts/followup_midblock_lora.py --work ... --resume                          # resume safely

Conditions (outside the locked Holm family; zero race labels at test time, single < 18 threshold):
  A_rebuilt            Plain L1 head on frozen CLIP (same-GPU baseline)
  D_bnd_plain_frozen   Follow-up 5 boundary BCE head on frozen CLIP (same-GPU ceiling ref)
  D_bnd_dro_frozen     Follow-up 5 Group-DRO boundary BCE head on frozen CLIP (same-GPU ceiling ref)
  M_plain_L1           LoRA (blocks 13-19, r=4) + plain L1 only (ablation: location without loss)
  M_bnd_plain          LoRA (blocks 13-19, r=4) + L1 + beta * BCE_at_18 (primary clean Pareto)
  M_bnd_dro            LoRA (blocks 13-19, r=4) + L1 + beta * GroupDRO_BCE_at_18 (primary max recall)

Outputs:
  WORK/tokens_b13.f16 + WORK/ckpt__*.npz  (temporary scratch, never in git)
  results/followups/midblock_lora.json    (aggregate only, atomically checkpointed per fold)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from _common import REPO
from configs import config as C
from followup_boundary_loss import (TAU, _auc, abstention_band_analysis,
                                    boundary_diagnostics, run_oof_remedy)
from run_model_f import a_heads, get_utkface
from src import metrics as M
from src import train as T
from src.folds import make_folds
from src.lora_clip import finish, last_block_cls_attention, tokens_before
from src.provenance import write_result
from src.train_f import FModel, _batches, _load, encode_f, predict_f

START = 13                                             # blocks 0..12 frozen and cached
DEFAULT_BLOCKS = [13, 14, 15, 16, 17, 18, 19]         # age-sharpening window (layers.json)

FIXED_M = {
    "rank": 4,
    "alpha": 8,
    "lora_dropout": 0.1,
    "lr": 1e-4,
    "weight_decay": 1e-2,
    "batch_size": 64,
    "max_epochs": 10,
    "tau": TAU,
    "k_per_slice": 8,
    "dro_eta": 0.1,
    "dro_cap": 5.0,
}

CONFIGS = {
    "M_plain_L1": {"mode": "plain", "beta": 0.0, "frozen_ref": "D_bnd_plain_frozen"},
    "M_bnd_plain": {"mode": "bnd_plain", "beta": 0.3, "frozen_ref": "D_bnd_plain_frozen"},
    "M_bnd_dro": {"mode": "bnd_dro", "beta": 0.3, "frozen_ref": "D_bnd_dro_frozen"},
}


def build_cache_at(rows, work, start, device):
    """Atomic cache of tokens entering block `start` (fp16 memmap) + exact frozen embeddings (fp32)."""
    from PIL import Image
    from src.clip_model import load_clip

    tok_f, emb_f = work / f"tokens_b{start}.f16", work / "emb_fp32.npy"
    model, preprocess, _, winfo = load_clip(device)
    visual = model.visual.float()
    n, L, d = len(rows), 257, visual.transformer.width
    if tok_f.exists() and emb_f.exists():
        return np.memmap(tok_f, np.float16, "r", shape=(n, L, d)), np.load(emb_f), visual, winfo

    tok_tmp = tok_f.with_name(tok_f.name + ".tmp")
    cache = np.memmap(tok_tmp, np.float16, "w+", shape=(n, L, d))
    emb = np.empty((n, visual.output_dim), np.float32)
    t0, bs = time.time(), 64
    with torch.no_grad():
        for b in range(0, n, bs):
            imgs = []
            for r in rows[b:b + bs]:
                with Image.open(r["path"]) as im:
                    imgs.append(preprocess(im.convert("RGB")))
            x = torch.stack(imgs).to(device)
            tok = tokens_before(visual, x, start)
            cache[b:b + bs] = tok.cpu().numpy().astype(np.float16)
            emb[b:b + bs] = finish(visual, tok, start).float().cpu().numpy()
            print(f"\rcache b{start} {min(b + bs, n)}/{n} ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    cache.flush()
    del cache
    tok_tmp.replace(tok_f)
    emb_tmp = emb_f.with_name(emb_f.stem + ".tmp.npy")
    np.save(emb_tmp, emb)
    emb_tmp.replace(emb_f)
    return np.memmap(tok_f, np.float16, "r", shape=(n, L, d)), emb, visual, winfo


def _dro_update(q, losses, eta, cap):
    """Exponentiated-gradient Group DRO weight update with iterative simplex cap projection."""
    q_new = q * np.exp(eta * np.clip(losses, 0.0, 10.0))
    q_new = q_new / q_new.sum()
    for _ in range(10):
        over = q_new > cap
        if not over.any():
            break
        rem = 1.0 - cap * over.sum()
        q_new[over] = cap
        q_new[~over] *= rem / max(q_new[~over].sum(), 1e-12)
    return q_new


def fit_midblock_f(cache, rows_tr, ytr, gtr, A_fn, mu, sd, visual, start, lora_blocks, cfg, epochs,
                   seed, device, rows_val=None, log=print):
    """Train LoRA in `lora_blocks` (with tokens cached at `start`) + head from `A_fn`.

    Modes:
      - 'plain' (beta=0): L1 on random main batch (reproduces src.train_f.fit_f exactly).
      - 'bnd_plain': L1(main) + beta * BCE_at_18(stratified 10-17 vs 18-25 aux batch).
      - 'bnd_dro':   L1(main) + beta * GroupDRO_BCE_at_18(stratified aux batch).

    Main and auxiliary losses run in two split forward/backward passes before scaler.step(opt),
    which yields identical gradients to a single combined pass while halving peak activation VRAM.
    """
    mode = cfg.get("mode", "plain")
    if mode not in ("plain", "bnd_plain", "bnd_dro"):
        raise ValueError(f"unknown mode: {mode!r}")
    beta = float(cfg.get("beta", 0.0))
    if mode == "plain" and beta != 0.0:
        raise ValueError(f"mode='plain' requires beta=0.0, got {beta}")

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = FModel(visual, start, lora_blocks, mu, sd, A_fn.model, cfg).to(device)
    params = model.lora_params + list(model.head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    y_mu, y_sd = float(A_fn.y_mu), float(A_fn.y_sd)
    rows_tr = np.asarray(rows_tr)
    ytr = np.asarray(ytr, float)
    gtr_arr = np.asarray(gtr)
    ystd = {int(r): (a - y_mu) / y_sd for r, a in zip(rows_tr, ytr)}
    yraw = {int(r): float(a) for r, a in zip(rows_tr, ytr)}
    is_bt = {int(r): (str(g) == "Black" and 10 <= float(a) <= 17) for r, a, g in zip(rows_tr, ytr, gtr_arr)}

    loss_fn = nn.L1Loss()
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    tau = float(cfg.get("tau", TAU))
    k_per_slice = int(cfg.get("k_per_slice", 8))

    # Build per-race boundary pools strictly inside rows_tr (zero val/test leakage)
    teen_pools, ya_pools, active_races = [], [], []
    if beta > 0.0:
        for race in sorted(set(gtr_arr.tolist())):
            tp = np.flatnonzero((gtr_arr == race) & (ytr >= 10) & (ytr <= 17))
            yp = np.flatnonzero((gtr_arr == race) & (ytr >= 18) & (ytr <= 25))
            if len(tp) > 0 and len(yp) > 0:
                teen_pools.append(tp)
                ya_pools.append(yp)
                active_races.append(race)
    n_races_act = len(teen_pools)
    n_slices = 2 * n_races_act
    active = (beta > 0.0) and (n_races_act > 0)
    rng_aux = np.random.default_rng(seed + 1319)

    if active and mode == "bnd_dro":
        dro_eta = float(cfg.get("dro_eta", 0.1))
        dro_cap = float(cfg.get("dro_cap", 5.0)) / n_slices
        q = np.full(n_slices, 1.0 / n_slices, dtype=np.float64)
    else:
        q = None

    def _sample_aux():
        """Return (sorted_cache_rows, true_yr, slice_ids) preserving alignment under memmap sort."""
        local_idx, sids = [], []
        for s_i, tp in enumerate(teen_pools):
            local_idx.append(rng_aux.choice(tp, size=k_per_slice, replace=True))
            sids.append(np.full(k_per_slice, s_i, dtype=np.int64))
        for s_i, yp in enumerate(ya_pools):
            local_idx.append(rng_aux.choice(yp, size=k_per_slice, replace=True))
            sids.append(np.full(k_per_slice, n_races_act + s_i, dtype=np.int64))
        li = np.concatenate(local_idx)
        sid = np.concatenate(sids)
        crows = rows_tr[li]
        ty = ytr[li]
        ord_a = np.argsort(crows, kind="stable")
        return crows[ord_a], ty[ord_a], sid[ord_a]

    use_amp = torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    info = {
        "n_lora_params": int(sum(p.numel() for p in model.lora_params)),
        "lora_blocks": list(lora_blocks),
        "start_block": int(start),
        "mode": mode,
        "beta": beta,
        "epoch_seconds": [],
        "train_mae_by_epoch": [],
        "train_black_teen_tpr_by_epoch": [],
        "active_races": active_races,
    }
    val_preds = [] if rows_val is not None else None

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        err_sum, n_seen, bt_hit, bt_n = 0.0, 0, 0, 0

        for b in _batches(rows_tr, cfg["batch_size"], gen):
            opt.zero_grad()

            # Pass 1: main random batch L1 loss
            srt, t = _load(cache, b, device)
            y = torch.tensor([ystd[int(r)] for r in srt], dtype=torch.float32, device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(t).float()
                loss_main = loss_fn(out, y)
            scaler.scale(loss_main).backward()

            with torch.no_grad():
                pred_yr = out.detach().float().cpu().numpy() * y_sd + y_mu
                true_yr = np.array([yraw[int(r)] for r in srt], dtype=float)
                err_sum += float(np.abs(pred_yr - true_yr).sum())
                n_seen += len(srt)
                bt_mask = np.array([is_bt[int(r)] for r in srt], dtype=bool)
                if bt_mask.any():
                    bt_hit += int((pred_yr[bt_mask] < C.CHILD_AGE_THRESHOLD).sum())
                    bt_n += int(bt_mask.sum())

            # Pass 2 (optional): stratified age-18 boundary BCE / Group DRO loss
            if active:
                a_rows, a_y, a_sid = _sample_aux()
                t_a = torch.from_numpy(np.asarray(cache[a_rows], dtype=np.float32)).to(device)
                ty_t = torch.from_numpy(a_y.astype(np.float32)).to(device)
                sid_t = torch.from_numpy(a_sid).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out_a = model(t_a).float()
                    pred_yr_a = out_a * y_sd + y_mu
                    logits_a = (C.CHILD_AGE_THRESHOLD - pred_yr_a) / tau
                    tgt_a = (ty_t < C.CHILD_AGE_THRESHOLD).float()
                    bce = bce_none(logits_a, tgt_a)
                    per_slice = torch.zeros(n_slices, dtype=bce.dtype, device=device)
                    per_slice.scatter_add_(0, sid_t, bce)
                    per_slice = per_slice / float(k_per_slice)
                    if mode == "bnd_plain":
                        aux_loss = per_slice.mean()
                    else:
                        with torch.no_grad():
                            lv = per_slice.detach().cpu().numpy().astype(np.float64)
                            q = _dro_update(q, lv, dro_eta, dro_cap)
                        qw = torch.as_tensor(q, dtype=per_slice.dtype, device=device)
                        aux_loss = (qw * per_slice).sum()
                    loss_aux = beta * aux_loss
                scaler.scale(loss_aux).backward()

            scaler.step(opt)
            scaler.update()

        info["epoch_seconds"].append(round(time.time() - t0, 1))
        info["train_mae_by_epoch"].append(round(err_sum / max(n_seen, 1), 4))
        info["train_black_teen_tpr_by_epoch"].append(None if bt_n == 0 else round(bt_hit / bt_n, 4))
        if rows_val is not None:
            val_preds.append(predict_f(model, cache, rows_val, y_mu, y_sd, device))
        log(f"  epoch {ep + 1}/{epochs}: {info['epoch_seconds'][-1]:.0f}s "
            f"| tr_MAE={info['train_mae_by_epoch'][-1]:.2f} tr_Bteen={info['train_black_teen_tpr_by_epoch'][-1]}")

    info["final_dro_weights"] = None if q is None else [round(float(x), 4) for x in q]

    def predict_fn(rows):
        return predict_f(model, cache, rows, y_mu, y_sd, device)

    predict_fn.encode = lambda rows: encode_f(model, cache, rows, device)
    predict_fn.model = model
    return predict_fn, (np.stack(val_preds) if val_preds is not None else None), info


def cls_attention_shift_summary(visual_frozen, visual_tuned, cache, rows_te, y_te, g_te,
                                start, device, seed=C.SEED, B=2000):
    """Total-variation last-block CLS attention shift on Black vs White teens (aggregate only)."""
    bt_mask = (g_te == "Black") & (y_te >= 10) & (y_te <= 17)
    wt_mask = (g_te == "White") & (y_te >= 10) & (y_te <= 17)
    sel_mask = bt_mask | wt_mask
    sel_rows = np.asarray(rows_te)[sel_mask]
    sel_g = np.asarray(g_te)[sel_mask]
    if len(sel_rows) == 0:
        return None

    def _attns(vis):
        out = []
        for b in _batches(sel_rows, 64):
            # Keep order matching b (load sequentially via argsort then unsort)
            ord_b = np.argsort(b, kind="stable")
            inv_b = np.argsort(ord_b)
            t = torch.from_numpy(np.asarray(cache[b[ord_b]], dtype=np.float32)).to(device)
            a = last_block_cls_attention(vis, t, start).float().cpu().numpy()[inv_b]
            out.append(a)
        return np.concatenate(out, axis=0)

    a0 = _attns(visual_frozen.to(device))
    a1 = _attns(visual_tuned.to(device))
    tv = 0.5 * np.abs(a1 - a0).sum(axis=1)
    tv_b = tv[sel_g == "Black"]
    tv_w = tv[sel_g == "White"]
    if len(tv_b) == 0 or len(tv_w) == 0:
        return None
    rng = np.random.default_rng(seed)
    boot_b = rng.choice(tv_b, size=(B, len(tv_b)), replace=True).mean(axis=1)
    boot_w = rng.choice(tv_w, size=(B, len(tv_w)), replace=True).mean(axis=1)
    diff = boot_b - boot_w
    return {
        "n_black_teens": int(len(tv_b)),
        "n_white_teens": int(len(tv_w)),
        "tv_shift_black": {"est": float(tv_b.mean()), "ci": [float(np.quantile(boot_b, 0.025)), float(np.quantile(boot_b, 0.975))]},
        "tv_shift_white": {"est": float(tv_w.mean()), "ci": [float(np.quantile(boot_w, 0.025)), float(np.quantile(boot_w, 0.975))]},
        "diff_black_minus_white": {"est": float(tv_b.mean() - tv_w.mean()),
                                   "ci": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]},
    }


def _val_curves(vp, y_va, g_va, ref):
    """Per-epoch validation curves for overfitting diagnosis."""
    bt = (g_va == "Black") & (y_va >= 10) & (y_va <= 17)
    b_pos = (g_va == "Black") & (y_va >= 15) & (y_va <= 17)
    b_neg = (g_va == "Black") & (y_va >= 18) & (y_va <= 21)
    stats, val_mae, val_bt, val_b_auc, val_wg, val_feas = [], [], [], [], [], []
    for p in vp:
        st = T.selection_stats_v3(p, y_va, g_va, ref)
        stats.append(st)
        val_mae.append(round(float(st["mae"]), 4))
        val_bt.append(round(float((p[bt] < C.CHILD_AGE_THRESHOLD).mean()), 4) if bt.any() else None)
        val_b_auc.append(round(float(_auc(p[b_pos], p[b_neg])), 4) if (b_pos.any() and b_neg.any()) else None)
        val_wg.append(round(float(st["worst_group_tpr"]), 4))
        val_feas.append(bool(st["feasible"]))
    return stats, {
        "val_mae_by_epoch": val_mae,
        "val_black_teen_tpr_by_epoch": val_bt,
        "val_black_auc_by_epoch": val_b_auc,
        "val_worst_group_tpr_by_epoch": val_wg,
        "val_feasible_by_epoch": val_feas,
    }


def _ckpt_path(work, name, k, tag=""):
    return work / f"ckpt__{name}{tag}__fold{k}.npz"


def _save_fold_ckpt(path, rows_te, pred_te, rec, sig):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, rows_te=np.asarray(rows_te, np.int64), pred_te=np.asarray(pred_te, np.float64),
             rec_json=np.array(json.dumps(rec)), sig_json=np.array(json.dumps(sig)))
    tmp.replace(path)


def _load_fold_ckpt(path, expected_sig):
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    sig = json.loads(str(z["sig_json"]))
    if sig != expected_sig:
        return None
    return z["rows_te"], z["pred_te"], json.loads(str(z["rec_json"]))


def run_midblock_config(name, cfg, blocks, start, cache, X, y, groups, folds, recA, visual,
                        device, fold_list, work, resume=False, on_fold_done=None, log=print,
                        betas=None, tag=""):
    """Run requested folds for one middle-block LoRA config with per-fold atomic checkpointing.

    betas: optional list of boundary-loss weights tuned on the inner fold together with the epoch
    (same worst_group_v3 rule as the frozen D grid). None, or plain mode, keeps cfg["beta"] fixed,
    which reproduces the original Follow-up 6 run exactly (trial 0 uses the original seed).
    """
    pred = np.full(len(y), np.nan)
    records = []
    attn_fold0 = None
    beta_list = [cfg["beta"]] if (not betas or cfg["mode"] == "plain") else [float(b) for b in betas]
    sig = {"name": name, "start": int(start), "blocks": list(blocks), "cfg": cfg}
    if len(beta_list) > 1:
        sig["betas"] = beta_list

    for k in fold_list:
        cp = _ckpt_path(work, name, k, tag)
        if resume:
            loaded = _load_fold_ckpt(cp, sig)
            if loaded is not None:
                rows_te, pred_te, rec = loaded
                pred[rows_te] = pred_te
                records.append(rec)
                if k == 0 and "fold0_cls_attention_shift" in rec:
                    attn_fold0 = rec["fold0_cls_attention_shift"]
                log(f"{name} fold {k}: loaded from checkpoint (epochs={rec['epochs']}, test MAE={rec['test_mae']:.2f})")
                if on_fold_done is not None:
                    on_fold_done(name, records, attn_fold0)
                continue

        t0 = time.time()
        (tr_in, va, tr_all), (st_in, ref_fn, ref), (st_all, refit_fn) = a_heads(X, y, groups, folds, recA[k], k, device)
        rows_in, rows_va, rows_all, rows_te = (np.flatnonzero(m) for m in (tr_in, va, tr_all, folds == k))
        log(f"{name} fold {k}: tuning on {len(rows_in)} rows, validation {len(rows_va)} "
            f"(blocks={blocks}, r={cfg['rank']}, mode={cfg['mode']}, betas={beta_list}, "
            f"k_per_slice={cfg.get('k_per_slice')}, dro_eta={cfg.get('dro_eta')})")

        trials = []
        for i, b in enumerate(beta_list):
            cfg_b = {**cfg, "beta": float(b)}
            _, vp, info_t = fit_midblock_f(
                cache, rows_in, y[rows_in], groups[rows_in], ref_fn, st_in.mu, st_in.sd,
                visual, start, blocks, cfg_b, cfg["max_epochs"], C.SEED + 1000 * k + i, device,
                rows_val=rows_va, log=log,
            )
            stats_b, vcurves_b = _val_curves(vp, y[rows_va], groups[rows_va], ref)
            best_b = min(range(len(stats_b)), key=lambda e: T._rank_key(stats_b[e], "worst_group_v3"))
            trials.append({"beta": float(b), "best": best_b, "stats": stats_b, "vcurves": vcurves_b,
                           "info_t": info_t, "_key": T._rank_key(stats_b[best_b], "worst_group_v3")})
        win = min(trials, key=lambda t: t["_key"])
        stats, vcurves, info_t, best = win["stats"], win["vcurves"], win["info_t"], win["best"]
        cfg_win = {**cfg, "beta": win["beta"]}
        log(f"{name} fold {k}: chose beta={win['beta']} x {best + 1} epochs "
            f"(val_wg={stats[best]['worst_group_tpr']:.3f}, "
            f"feas={stats[best]['feasible']}, val_Bteen={vcurves['val_black_teen_tpr_by_epoch'][best]}, "
            f"val_BAUC={vcurves['val_black_auc_by_epoch'][best]}); refit on {len(rows_all)} rows")

        fn, _, info_r = fit_midblock_f(
            cache, rows_all, y[rows_all], groups[rows_all], refit_fn, st_all.mu, st_all.sd,
            visual, start, blocks, cfg_win, best + 1, C.SEED + 1000 * k, device, log=log,
        )
        pred_te = fn(rows_te)
        pred[rows_te] = pred_te

        rec = {
            "test_fold": int(k),
            "beta": float(win["beta"]),
            "epochs": int(best + 1),
            "lora_blocks": list(blocks),
            "inner_val_worst_group_tpr": float(stats[best]["worst_group_tpr"]),
            "inner_val_feasible": bool(stats[best]["feasible"]),
            "inner_val_mae": float(stats[best]["mae"]),
            "test_mae": float(np.abs(pred_te - y[rows_te]).mean()),
            "n_lora_params": int(info_r["n_lora_params"]),
            "epoch_seconds_tuning": info_t["epoch_seconds"],
            "epoch_seconds_refit": info_r["epoch_seconds"],
            "train_mae_by_epoch_tuning": info_t["train_mae_by_epoch"],
            "train_black_teen_tpr_by_epoch_tuning": info_t["train_black_teen_tpr_by_epoch"],
            **vcurves,
            "final_dro_weights_refit": info_r["final_dro_weights"],
            "seconds": round(time.time() - t0, 1),
        }
        if len(trials) > 1:
            rec["tuning_by_beta"] = [
                {"beta": t["beta"], "best_epoch": t["best"] + 1,
                 "val_worst_group_tpr": float(t["stats"][t["best"]]["worst_group_tpr"]),
                 "val_feasible": bool(t["stats"][t["best"]]["feasible"]),
                 "train_black_teen_tpr_by_epoch": t["info_t"]["train_black_teen_tpr_by_epoch"],
                 **t["vcurves"]}
                for t in trials
            ]
        if k == 0:
            attn_fold0 = cls_attention_shift_summary(
                visual, fn.model.visual, cache, rows_te, y[rows_te], groups[rows_te], start, device,
            )
            rec["fold0_cls_attention_shift"] = attn_fold0

        _save_fold_ckpt(cp, rows_te, pred_te, rec, sig)
        records.append(rec)
        log(f"{name} fold {k}: test MAE={rec['test_mae']:.2f} ({rec['seconds']:.0f}s)")
        if on_fold_done is not None:
            on_fold_done(name, records, attn_fold0)

    return pred, records, attn_fold0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="Scratch directory with >=20 GB free (never in git)")
    ap.add_argument("--configs", default="M_plain_L1,M_bnd_plain,M_bnd_dro")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--blocks", default="13,14,15,16,17,18,19")
    ap.add_argument("--start", type=int, default=START)
    ap.add_argument("--rank", type=int, default=FIXED_M["rank"])
    ap.add_argument("--alpha", type=int, default=FIXED_M["alpha"])
    ap.add_argument("--lr", type=float, default=FIXED_M["lr"])
    ap.add_argument("--weight-decay", type=float, default=FIXED_M["weight_decay"])
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--betas", default=None,
                    help="Comma list of boundary-loss weights tuned on the inner fold with the epoch "
                         "(e.g. 0.1,0.3); omit to keep --beta fixed (original Follow-up 6)")
    ap.add_argument("--k-per-slice", type=int, default=FIXED_M["k_per_slice"],
                    help="Aux boundary images per race x side per step (8 = original; 2 matches frozen D's "
                         "reuse rate at batch 64)")
    ap.add_argument("--dro-eta", type=float, default=FIXED_M["dro_eta"],
                    help="Group-DRO step size (0.1 = original; 0.025 keeps per-epoch movement like D with k=2)")
    ap.add_argument("--tag", default="",
                    help="Suffix for the output JSON and checkpoints so a rerun never overwrites the original")
    ap.add_argument("--plan", default="docs/FOLLOWUP_MIDBLOCK_LORA.md")
    ap.add_argument("--max-epochs", type=int, default=FIXED_M["max_epochs"])
    ap.add_argument("--skip-frozen-refs", action="store_true",
                    help="Skip rebuilding frozen D_bnd_plain/D_bnd_dro ceiling references")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    t_all = time.time()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blocks = [int(b) for b in a.blocks.split(",")]
    assert min(blocks) >= a.start, f"blocks {blocks} must all be >= start={a.start}"
    fold_list = [int(f) for f in a.folds.split(",")]
    assert len(set(fold_list)) == len(fold_list) and set(fold_list) <= set(range(C.N_FOLDS)), fold_list
    full_cv = len(fold_list) == C.N_FOLDS
    tag = f"_{a.tag}" if a.tag else ""
    betas = [float(b) for b in a.betas.split(",")] if a.betas else None
    out_path = (REPO / "results" / "followups" / f"midblock_lora{tag}.json" if full_cv
                else REPO / "results" / "timing" / f"midblock_lora{tag}_folds{a.folds.replace(',', '')}.json")

    rows = get_utkface(work)
    ids = np.array([r["id"] for r in rows])
    y = np.array([r["age"] for r in rows], float)
    groups = np.array([r["group"] for r in rows])
    cache, X, visual, winfo = build_cache_at(rows, work, a.start, device)
    fold_of = make_folds(list(ids), list(groups), list(y))
    folds = np.array([fold_of[i] for i in ids])

    # 1. Same-GPU baseline A_rebuilt
    print("\n=== A_rebuilt (same-GPU baseline) ===", flush=True)
    predA, recA = T.oof_predictions(X, y, folds, T.GRID_A, T.FIXED_A, device, groups=groups, select="mae")
    refA = [{"chosen": r["chosen"], "epochs": r["epochs"], "inner_val_mae": r["inner_val_mae"]} for r in recA]
    dA = M.prepare(M.frame(ids, groups, y, predA))
    plan = M.BootPlan(dA)
    repA = M.model_report(dA, plan)
    diagA = boundary_diagnostics(predA, y, groups)
    committedA = json.loads((REPO / "results/models/A.json").read_text())["report"]["tpr_gap_W_minus_B"]["est"]
    print(f"A_rebuilt: gap={100*repA['tpr_gap_W_minus_B']['est']:.1f} pts (committed {100*committedA:.1f}) | "
          f"B_teen={repA['by_group']['Black']['tpr_teen']['est']:.3f} | "
          f"B_AUC={diagA['auc_15_17_vs_18_21']['Black']['est']:.3f} | MAE={repA['mae_overall']['est']:.2f}", flush=True)

    conditions = {
        "A_rebuilt": {"report": repA, "boundary_diag": diagA, "folds": refA,
                      "abstention_band": abstention_band_analysis(predA, y, groups)},
    }

    # 2. Same-GPU frozen-CLIP boundary-loss ceiling references (fast on CUDA, ~1-2 min)
    frozen_dfs = {}
    if not a.skip_frozen_refs:
        frozen_specs = [
            ("D_bnd_plain_frozen",
             {"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "beta": [0.1, 0.3, 1.0, 3.0]},
             {**T.FIXED_A, "hidden": 512, "max_epochs": 40, "mode": "bnd_plain", "tau": TAU, "k_per_slice": 8}),
            ("D_bnd_dro_frozen",
             {"lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-2], "beta": [0.1, 0.3, 1.0, 3.0]},
             {**T.FIXED_A, "hidden": 512, "max_epochs": 40, "mode": "bnd_dro", "tau": TAU, "k_per_slice": 8,
              "dro_eta": 0.1, "dro_cap": 5.0}),
        ]
        for fname, fgrid, ffixed in frozen_specs:
            print(f"\n=== {fname} (same-GPU frozen ceiling ref) ===", flush=True)
            t0 = time.time()
            pF, recF = run_oof_remedy(X, y, groups, folds, fgrid, ffixed, refA, device)
            dF = M.prepare(M.frame(ids, groups, y, pF))
            frozen_dfs[fname] = dF
            repF = M.model_report(dF, plan)
            pairF = M.paired_vs_A(dA, dF, plan)
            diagF = boundary_diagnostics(pF, y, groups)
            gr = pairF["gap_reduction_A_minus_M"]
            print(f"-> {fname}: gap={100*repF['tpr_gap_W_minus_B']['est']:.1f} pts "
                  f"(red={100*gr['est']:+.1f} [{100*gr['ci'][0]:+.1f}, {100*gr['ci'][1]:+.1f}], p={gr['p_one_sided']:.3f}) | "
                  f"B_teen={repF['by_group']['Black']['tpr_teen']['est']:.3f} | "
                  f"B_AUC={diagF['auc_15_17_vs_18_21']['Black']['est']:.3f} | "
                  f"MAE={repF['mae_overall']['est']:.2f} ({time.time()-t0:.1f}s)", flush=True)
            conditions[fname] = {
                "report": repF, "paired_vs_A": pairF, "boundary_diag": diagF,
                "folds": recF, "abstention_band": abstention_band_analysis(pF, y, groups),
                "seconds": round(time.time() - t0, 1),
            }

    base_cfg = {**FIXED_M, "rank": a.rank, "alpha": a.alpha, "lr": a.lr,
                "weight_decay": a.weight_decay, "max_epochs": a.max_epochs,
                "k_per_slice": a.k_per_slice, "dro_eta": a.dro_eta}

    def _save(complete=False):
        payload = {
            "followup": "6: Middle-block LoRA (blocks 13-19) + Age-18 boundary loss",
            "plan": a.plan,
            "tag": a.tag,
            "betas_tuned": betas,
            "start_block": a.start,
            "lora_blocks": blocks,
            "base_cfg": base_cfg,
            "folds_requested": fold_list,
            "device": device,
            "torch": torch.__version__,
            "clip_weights": winfo,
            "A_committed_gap": committedA,
            "complete": complete,
            "conditions": conditions,
            "seconds_total": round(time.time() - t_all, 1),
        }
        return write_result(out_path, payload, C.as_dict(), REPO)

    _save(complete=False)

    # 3. Middle-block LoRA conditions
    for name in a.configs.split(","):
        spec = CONFIGS[name]
        cfg = {**base_cfg, "mode": spec["mode"], "beta": 0.0 if spec["mode"] == "plain" else a.beta}
        print(f"\n=== {name} (blocks {blocks}, mode={cfg['mode']}, beta={cfg['beta']}) ===", flush=True)
        t0 = time.time()

        def _on_fold(cname, recs, attn0):
            conditions[cname] = {
                "cfg": cfg, "lora_blocks": blocks, "folds": recs,
                "fold0_cls_attention_shift": attn0, "complete_folds": len(recs),
            }
            _save(complete=False)

        pred, recs, attn0 = run_midblock_config(
            name, cfg, blocks, a.start, cache, X, y, groups, folds, recA, visual,
            device, fold_list, work, resume=a.resume, on_fold_done=_on_fold,
            betas=betas, tag=tag,
        )
        entry = {
            "cfg": cfg, "lora_blocks": blocks, "folds": recs,
            "fold0_cls_attention_shift": attn0, "seconds": round(time.time() - t0, 1),
        }
        if full_cv:
            dM = M.prepare(M.frame(ids, groups, y, pred))
            repM = M.model_report(dM, plan)
            pairA = M.paired_vs_A(dA, dM, plan)
            diagM = boundary_diagnostics(pred, y, groups)
            entry.update({
                "report": repM,
                "paired_vs_A": pairA,
                "boundary_diag": diagM,
                "abstention_band": abstention_band_analysis(pred, y, groups),
            })
            fref = spec["frozen_ref"]
            if fref in frozen_dfs:
                entry["paired_vs_frozen_ref"] = {"ref_name": fref, **M.paired_vs_A(frozen_dfs[fref], dM, plan)}
            gr = pairA["gap_reduction_A_minus_M"]
            f_str = ""
            if "paired_vs_frozen_ref" in entry:
                gf = entry["paired_vs_frozen_ref"]["gap_reduction_A_minus_M"]
                f_str = f" | vs {fref}: {100*gf['est']:+.1f} [{100*gf['ci'][0]:+.1f}, {100*gf['ci'][1]:+.1f}] p={gf['p_one_sided']:.3f}"
            print(f"-> {name}: gap={100*repM['tpr_gap_W_minus_B']['est']:.1f} pts "
                  f"(vs A: {100*gr['est']:+.1f} [{100*gr['ci'][0]:+.1f}, {100*gr['ci'][1]:+.1f}], p={gr['p_one_sided']:.3f}){f_str} | "
                  f"B_teen={repM['by_group']['Black']['tpr_teen']['est']:.3f} "
                  f"W_teen={repM['by_group']['White']['tpr_teen']['est']:.3f} | "
                  f"max_FPR={max(x['fpr_adult']['est'] for x in repM['by_group'].values()):.3f} | "
                  f"B_AUC={diagM['auc_15_17_vs_18_21']['Black']['est']:.3f} | "
                  f"MAE={repM['mae_overall']['est']:.2f} ({entry['seconds']:.1f}s)", flush=True)
        conditions[name] = entry
        _save(complete=False)

    out_p = _save(complete=True)
    print("\nSaved ->", out_p, f"(total {round(time.time() - t_all, 1):.1f}s)")


if __name__ == "__main__":
    main()
