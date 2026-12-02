"""Local tests for model F (LoRA in CLIP's last blocks) on a small random ViT; no downloads.

  python tests/test_model_f.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import train as T  # noqa: E402
from src.lora_clip import finish, last_block_cls_attention, tokens_before  # noqa: E402
from src.train_f import FIXED_F, encode_f, fit_f, predict_f  # noqa: E402

GROUPS = ["White", "Black", "Asian", "Indian", "Others"]


def setup(n=48, seed=0):
    import open_clip
    torch.manual_seed(seed)
    visual = open_clip.create_model("ViT-B-32", pretrained=None, force_quick_gelu=True).visual.eval()
    rng = np.random.default_rng(seed)
    imgs = torch.randn(n, 3, 224, 224)
    with torch.no_grad():
        emb = visual(imgs).numpy().astype(np.float32)
        cache = tokens_before(visual, imgs, 9).numpy().astype(np.float16)
    ages = rng.integers(0, 80, n).astype(float)
    groups = rng.choice(GROUPS, n)
    return visual, emb, cache, ages, groups


def test_step0_equals_A_and_training_moves_only_lora_and_head():
    visual, emb, cache, ages, groups = setup()
    rows = np.arange(len(ages))
    st = T.Standardiser().fit(emb)
    sA = {**T.FIXED_A, "hidden": 32, "lr": 3e-3, "weight_decay": 1e-4}
    A_fn, _, _ = T.fit_head(st(emb), ages, sA, 5, 0, "cpu")
    predA = A_fn(st(emb))
    cfg = {**FIXED_F, "batch_size": 16, "lr": 1e-3}
    # epochs = 0: the untrained F must give A's predictions
    F0, _, _ = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [9, 10, 11], cfg, 0, 0, "cpu",
                     log=lambda *_: None)
    d0 = np.abs(F0(rows) - predA).max()
    assert d0 < 0.05, d0          # fp16 token cache: small rounding only
    before = {k: v.clone() for k, v in visual.state_dict().items()}
    F3, vp, info = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [9, 10, 11], cfg, 3, 0, "cpu",
                         rows_val=rows, log=lambda *_: None)
    mae0, mae3 = np.abs(predA - ages).mean(), np.abs(F3(rows) - ages).mean()
    print(f"  step-0 max |F - A| = {d0:.4f} yrs; train MAE A {mae0:.2f} -> F after 3 epochs {mae3:.2f}; "
          f"LoRA params {info['n_lora_params']}")
    assert mae3 < mae0
    assert vp.shape == (3, len(rows))
    for k, v in visual.state_dict().items():           # the original CLIP is untouched
        assert torch.equal(v, before[k]), k
    m = F3.model
    assert all(not p.requires_grad for n, p in m.visual.named_parameters() if "lora_" not in n)
    assert any(p.abs().sum() > 0 for p in [m.visual.transformer.resblocks[11].attn.lora_B])


def test_f2_adversary_runs():
    visual, emb, cache, ages, groups = setup(seed=1)
    rows = np.arange(len(ages))
    st = T.Standardiser().fit(emb)
    A_fn, _, _ = T.fit_head(st(emb), ages, {**T.FIXED_A, "hidden": 32, "lr": 3e-3, "weight_decay": 1e-4}, 3, 0, "cpu")
    F2, _, info = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [11],
                        {**FIXED_F, "batch_size": 16}, 2, 0, "cpu", adversary=True, log=lambda *_: None)
    assert len(info["adv_bal_acc_by_epoch"]) == 2 and np.isfinite(F2(rows)).all()


def test_finish_matches_full_forward():
    visual, emb, cache, ages, groups = setup(n=4, seed=2)
    with torch.no_grad():
        e = finish(visual, torch.from_numpy(cache.astype(np.float32)), 9).numpy()
    assert np.abs(e - emb).max() < 0.05     # fp16 storage of the tokens


def test_f2_four_classes_and_guards():
    visual, emb, cache, ages, _ = setup(n=32, seed=3)
    rows = np.arange(len(ages))
    groups4 = np.array(["White", "Black", "Asian", "Indian"] * 8)
    st = T.Standardiser().fit(emb)
    A_fn, _, _ = T.fit_head(st(emb), ages, {**T.FIXED_A, "hidden": 32, "lr": 3e-3, "weight_decay": 1e-4}, 3, 0, "cpu")
    F2, _, info = fit_f(cache, rows, ages, groups4, A_fn, st.mu, st.sd, visual, 9, [11],
                        {**FIXED_F, "batch_size": 16}, 2, 0, "cpu", adversary=True, log=lambda *_: None)
    assert len(info["adv_bal_acc_by_epoch"]) == 2
    assert all(0.0 <= v <= 1.0 for v in info["adv_bal_acc_by_epoch"])
    # duplicate rows rejected in predict_f
    try:
        F2(np.array([0, 0, 1]))
        raise AssertionError("predict_f accepted duplicate rows")
    except AssertionError as e:
        assert "duplicate" in str(e)
    # unsupported adv_target rejected in fit_f
    try:
        fit_f(cache, rows, ages, groups4, A_fn, st.mu, st.sd, visual, 9, [11],
              {**FIXED_F, "batch_size": 16, "adv_target": "prior"}, 1, 0, "cpu", adversary=True, log=lambda *_: None)
        raise AssertionError("fit_f accepted unsupported adv_target")
    except AssertionError as e:
        assert "max_ce" in str(e)


def test_last_block_cls_attention_before_and_after_lora():
    visual, emb, cache, ages, groups = setup(n=16, seed=4)
    rows = np.arange(len(ages))
    st = T.Standardiser().fit(emb)
    A_fn, _, _ = T.fit_head(st(emb), ages, {**T.FIXED_A, "hidden": 32, "lr": 3e-3, "weight_decay": 1e-4}, 3, 0, "cpu")
    cfg = {**FIXED_F, "batch_size": 8, "lr": 1e-3}
    tok = torch.from_numpy(cache[:4].astype(np.float32))
    a_frozen = last_block_cls_attention(visual, tok, 9)
    assert a_frozen.shape == (4, cache.shape[1]) and torch.allclose(a_frozen.sum(1), torch.ones(4), atol=1e-5)
    # step 0 (B = 0): LoRA attention matches frozen attention exactly
    F0, _, _ = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [11], cfg, 0, 0, "cpu", log=lambda *_: None)
    a_step0 = last_block_cls_attention(F0.model.visual, tok, 9)
    assert torch.allclose(a_frozen, a_step0, atol=1e-5), (a_frozen - a_step0).abs().max()
    # after training: CLS attention shifts
    F2, _, _ = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [11], cfg, 3, 0, "cpu", log=lambda *_: None)
    a_after = last_block_cls_attention(F2.model.visual, tok, 9)
    assert torch.allclose(a_after.sum(1), torch.ones(4), atol=1e-5)
    assert float((a_after - a_frozen).abs().max()) > 1e-4
    # need_weights=True and attn_mask with keep_cls_attention=True raise
    attn = F2.model.visual.transformer.resblocks[11].attn
    x_dummy = torch.randn(2, 5, visual.transformer.width)
    for kw in ({"need_weights": True}, {"attn_mask": torch.zeros(5, 5)}):
        attn.keep_cls_attention = "attn_mask" in kw
        try:
            attn(x_dummy, **kw)
            raise AssertionError(f"LoRAAttention accepted {kw}")
        except AssertionError:
            pass
        finally:
            attn.keep_cls_attention = False


def test_train_curves_encode_f_and_determinism():
    visual, emb, cache, ages, groups = setup(n=40, seed=5)
    # Guarantee Black teens (10-17) are present so train_black_teen_tpr_by_epoch is finite
    ages[:8] = np.array([11, 12, 13, 14, 15, 16, 17, 15], dtype=float)
    groups[:8] = "Black"
    rows = np.arange(len(ages))
    st = T.Standardiser().fit(emb)
    A_fn, _, _ = T.fit_head(st(emb), ages, {**T.FIXED_A, "hidden": 32, "lr": 3e-3, "weight_decay": 1e-4}, 3, 0, "cpu")
    cfg = {**FIXED_F, "batch_size": 16, "lr": 1e-3}
    F1, _, info1 = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [11], cfg, 3, 7, "cpu",
                         adversary=True, log=lambda *_: None)
    F2, _, info2 = fit_f(cache, rows, ages, groups, A_fn, st.mu, st.sd, visual, 9, [11], cfg, 3, 7, "cpu",
                         adversary=True, log=lambda *_: None)
    assert len(info1["train_mae_by_epoch"]) == 3 and all(np.isfinite(x) and x >= 0 for x in info1["train_mae_by_epoch"])
    assert len(info1["train_black_teen_tpr_by_epoch"]) == 3
    assert all(0.0 <= x <= 1.0 for x in info1["train_black_teen_tpr_by_epoch"])
    assert info1["train_mae_by_epoch"] == info2["train_mae_by_epoch"]
    assert info1["train_black_teen_tpr_by_epoch"] == info2["train_black_teen_tpr_by_epoch"]
    # encode_f matches F.encode, preserves arbitrary row order, and rejects duplicates
    perm = np.array([7, 2, 15, 0, 39, 11])
    z1 = F1.encode(perm)
    z2 = encode_f(F1.model, cache, perm, "cpu")
    z_full = F1.encode(rows)
    assert z1.shape == (len(perm), 32) and z1.dtype == np.float32
    assert np.allclose(z1, z2, atol=1e-6)
    assert np.allclose(z1, z_full[perm], atol=1e-6)
    assert np.allclose(F1(rows), F2(rows), atol=1e-6)
    assert np.allclose(F1.encode(rows), F2.encode(rows), atol=1e-6)
    try:
        F1.encode(np.array([1, 1, 2]))
        raise AssertionError("encode_f accepted duplicate rows")
    except AssertionError as e:
        assert "duplicate" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
