"""Unit tests for Follow-up 6 (scripts/followup_midblock_lora.py) on a small random ViT-B/32; no downloads.

  python tests/test_followup_midblock_lora.py
"""

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import followup_midblock_lora as FM  # noqa: E402
from src import train as T  # noqa: E402
from src.lora_clip import tokens_before  # noqa: E402
from src.train_f import FModel, fit_f  # noqa: E402

GROUPS = ["White", "Black", "Asian", "Indian", "Others"]


def setup_midblock(n=60, start=6, seed=0):
    import open_clip
    torch.manual_seed(seed)
    visual = open_clip.create_model("ViT-B-32", pretrained=None, force_quick_gelu=True).visual.eval()
    rng = np.random.default_rng(seed)
    imgs = torch.randn(n, 3, 224, 224)
    with torch.no_grad():
        emb = visual(imgs).numpy().astype(np.float32)
        cache = tokens_before(visual, imgs, start).numpy().astype(np.float16)
    # Guarantee teens (10-17) and young adults (18-25) across all 5 races
    ages = np.concatenate([
        np.tile([14.0, 16.0, 19.0, 21.0], 5),
        rng.integers(2, 70, size=n - 20).astype(float),
    ])
    groups = np.concatenate([
        np.repeat(GROUPS, 4),
        rng.choice(GROUPS, size=n - 20),
    ])
    st = T.Standardiser().fit(emb)
    sA = {**T.FIXED_A, "hidden": 32, "lr": 3e-3, "weight_decay": 1e-4}
    A_fn, _, _ = T.fit_head(st(emb), ages, sA, 3, 0, "cpu")
    return visual, emb, cache, ages, groups, st, A_fn


def test_plain_mode_matches_fit_f_exactly():
    visual, emb, cache, ages, groups, st, A_fn = setup_midblock(n=40, start=6, seed=0)
    rows = np.arange(len(ages))
    blocks = [6, 7, 8, 9]  # middle blocks; blocks 10-11 stay frozen
    cfg_base = {**FM.FIXED_M, "batch_size": 16, "lr": 1e-3, "mode": "plain", "beta": 0.0}
    fn_ref, vp_ref, _ = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 6, blocks,
                              cfg_base, 2, 0, "cpu", rows_val=rows, adversary=False, log=lambda *_: None)
    fn_mid, vp_mid, _ = FM.fit_midblock_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 6, blocks,
                                          cfg_base, 2, 0, "cpu", rows_val=rows, log=lambda *_: None)
    diff_p = float(np.abs(fn_ref(rows) - fn_mid(rows)).max())
    diff_v = float(np.abs(vp_ref - vp_mid).max())
    assert diff_p < 1e-5, f"plain pred diff={diff_p}"
    assert diff_v < 1e-5, f"plain val diff={diff_v}"


def test_middle_block_grad_flow_and_frozen_late_blocks():
    visual, emb, cache, ages, groups, st, A_fn = setup_midblock(n=60, start=6, seed=1)
    rows = np.arange(len(ages))
    blocks = [6, 7, 8, 9]
    before = {k: v.clone() for k, v in visual.state_dict().items()}

    for mode in ("bnd_plain", "bnd_dro"):
        cfg = {**FM.FIXED_M, "batch_size": 20, "lr": 1e-3, "mode": mode, "beta": 0.5, "k_per_slice": 2}
        fn, vp, info = FM.fit_midblock_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 6, blocks,
                                         cfg, 2, 0, "cpu", rows_val=rows, log=lambda *_: None)
        assert vp.shape == (2, len(rows)) and np.isfinite(fn(rows)).all()
        m = fn.model
        # Original visual untouched
        for k, v in visual.state_dict().items():
            assert torch.equal(v, before[k]), f"mutated original visual: {k}"
        # Every middle LoRA block moved through frozen blocks 10-11
        for bi in blocks:
            lb = m.visual.transformer.resblocks[bi].attn.lora_B
            assert lb.requires_grad and lb.abs().sum().item() > 0, f"{mode}: block {bi} lora_B did not move"
        # Late blocks 10-11 and all non-LoRA weights stayed strictly frozen & unchanged
        for n_p, p in m.visual.named_parameters():
            if "lora_" not in n_p:
                assert not p.requires_grad, f"non-LoRA param trainable: {n_p}"
        for bi in (10, 11):
            for k, v in m.visual.transformer.resblocks[bi].state_dict().items():
                assert torch.equal(v, before[f"transformer.resblocks.{bi}.{k}"]), f"late block {bi}.{k} changed"
        if mode == "bnd_dro":
            w = info["final_dro_weights"]
            assert w is not None and len(w) == 10 and abs(sum(w) - 1.0) < 1e-3


def test_split_pass_matches_single_pass_gradients():
    visual, emb, cache, ages, groups, st, A_fn = setup_midblock(n=32, start=6, seed=2)
    blocks = [6, 7, 8, 9]
    cfg = {**FM.FIXED_M, "rank": 4, "alpha": 8, "lora_dropout": 0.0}
    torch.manual_seed(0)
    m_single = FModel(visual, 6, blocks, st.mu, st.sd, A_fn.model, cfg)
    m_split = copy.deepcopy(m_single)

    t_main = torch.from_numpy(cache[:12].astype(np.float32))
    y_main = torch.from_numpy(((ages[:12] - A_fn.y_mu) / A_fn.y_sd).astype(np.float32))
    t_aux = torch.from_numpy(cache[12:24].astype(np.float32))
    y_aux = torch.from_numpy(ages[12:24].astype(np.float32))
    l1, bce = nn.L1Loss(), nn.BCEWithLogitsLoss()

    def _aux(m):
        pred_yr = m(t_aux) * A_fn.y_sd + A_fn.y_mu
        return 0.3 * bce((18.0 - pred_yr) / 2.0, (y_aux < 18.0).float())

    # Single combined backward (same dropout seed as split pass)
    torch.manual_seed(99)
    (l1(m_single(t_main), y_main) + _aux(m_single)).backward()
    # Split-pass backward
    torch.manual_seed(99)
    l1(m_split(t_main), y_main).backward()
    _aux(m_split).backward()

    for (n1, p1), (n2, p2) in zip(m_single.named_parameters(), m_split.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            diff = float((p1.grad - p2.grad).abs().max().item())
            assert diff < 1e-5, f"split-pass grad mismatch on {n1}: {diff}"


def test_cls_attention_shift_and_val_curves():
    visual, emb, cache, ages, groups, st, A_fn = setup_midblock(n=60, start=6, seed=3)
    rows = np.arange(len(ages))
    blocks = [6, 7, 8, 9]
    # Zero shift against self
    s0 = FM.cls_attention_shift_summary(visual, visual, cache, rows, ages, groups, 6, "cpu", B=100)
    assert s0 is not None and s0["tv_shift_black"]["est"] < 1e-6 and s0["tv_shift_white"]["est"] < 1e-6

    # Non-zero shift after training middle blocks
    cfg = {**FM.FIXED_M, "batch_size": 20, "lr": 1e-3, "mode": "bnd_plain", "beta": 0.5, "k_per_slice": 2}
    fn, vp, _ = FM.fit_midblock_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 6, blocks,
                                  cfg, 2, 0, "cpu", rows_val=rows, log=lambda *_: None)
    s1 = FM.cls_attention_shift_summary(visual, fn.model.visual, cache, rows, ages, groups, 6, "cpu", B=100)
    assert s1["tv_shift_black"]["est"] > 0.0 and s1["tv_shift_white"]["est"] > 0.0

    # Validation curves sanity
    ref = T.group_fpr_mae(A_fn(st(emb)), ages, groups)
    ref["tpr"] = T.group_tpr(A_fn(st(emb)), ages, groups)
    stats, vc = FM._val_curves(vp, ages, groups, ref)
    assert len(stats) == 2 and len(vc["val_mae_by_epoch"]) == 2 and len(vc["val_black_auc_by_epoch"]) == 2


def test_checkpoint_roundtrip_and_guards():
    with tempfile.TemporaryDirectory() as td:
        p = FM._ckpt_path(Path(td), "M_bnd_plain", 0)
        sig = {"name": "M_bnd_plain", "start": 13, "blocks": FM.DEFAULT_BLOCKS, "cfg": FM.FIXED_M}
        rec = {"test_fold": 0, "epochs": 4, "test_mae": 4.5}
        FM._save_fold_ckpt(p, np.array([1, 5, 9]), np.array([15.2, 22.1, 31.0]), rec, sig)
        r_te, p_te, r_out = FM._load_fold_ckpt(p, sig)
        assert np.array_equal(r_te, [1, 5, 9]) and np.allclose(p_te, [15.2, 22.1, 31.0]) and r_out == rec
        # Mismatched sig returns None
        assert FM._load_fold_ckpt(p, {**sig, "start": 14}) is None

    # Invalid mode / plain with beta > 0 raises ValueError
    visual, emb, cache, ages, groups, st, A_fn = setup_midblock(n=24, start=6, seed=4)
    rows = np.arange(len(ages))
    for bad in ({"mode": "bogus", "beta": 0.0}, {"mode": "plain", "beta": 0.3}):
        try:
            FM.fit_midblock_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 6, [6],
                              {**FM.FIXED_M, **bad}, 1, 0, "cpu", log=lambda *_: None)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
