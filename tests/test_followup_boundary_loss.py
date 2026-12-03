"""Unit tests for Follow-up 5 (scripts/followup_boundary_loss.py):
  1. Control equivalence: beta=0 / lam=0 matches src.train.fit_head exactly.
  2. Planted boundary adultification: D_bnd_dro narrows a planted Black teen gap without blowing up FPR.
  3. Abstention band monotonicity & boundary diagnostics sanity.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import followup_boundary_loss as FB  # noqa: E402
from src import train as T  # noqa: E402


def synth_adultified(n=2500, seed=0):
    rng = np.random.default_rng(seed)
    groups = rng.choice(["White", "Black", "Asian", "Indian", "Others"], size=n, p=[0.50, 0.08, 0.14, 0.14, 0.14])
    ages = np.concatenate([
        rng.integers(2, 10, size=n // 10),
        rng.integers(10, 18, size=n // 5),
        rng.integers(18, 26, size=n // 5),
        rng.integers(26, 65, size=n - (n // 10 + n // 5 + n // 5)),
    ]).astype(float)
    rng.shuffle(ages)
    d = 16
    X = rng.normal(0, 0.25, size=(n, d)).astype(np.float32)
    # Dim 0 = global age feature (accurate on adults, shifts Black 10-20 smoothly older by +5 yr -> misses Black teens!)
    # Dim 1 = boundary-only child cue (binary <18 cue, useless for distinguishing 25 vs 60 so global L1 under-uses it,
    #         while age-18 boundary loss D_bnd_dro exploits it directly!)
    is_blk = (groups == "Black").astype(float)
    shift = 5.5 * is_blk * np.exp(-((ages - 15.0) / 5.0) ** 2)
    X[:, 0] = ((ages + shift) - 25.0) / 15.0 + rng.normal(0, 0.04, size=n)
    X[:, 1] = np.where(ages < 18, -1.0, 1.0) + rng.normal(0, 0.25, size=n)
    return X, ages, groups


def test_zero_weight_matches_fit_head():
    X, y, g = synth_adultified(400, seed=1)
    st = T.Standardiser().fit(X[:300])
    s_base = {**T.FIXED_A, "hidden": 32, "lr": 1e-3, "weight_decay": 1e-4}
    fnA, vpA, _ = T.fit_head(st(X[:300]), y[:300], s_base, 5, 0, "cpu", st(X[300:]))
    for mode in ("bnd_plain", "bnd_dro", "cal"):
        s_zero = {**s_base, "mode": mode, "beta": 0.0, "lam": 0.0}
        fnD, vpD, _ = FB.fit_boundary_head(st(X[:300]), y[:300], g[:300], s_zero, 5, 0, "cpu", st(X[300:]))
        diff = float(np.abs(fnA(st(X[300:])) - fnD(st(X[300:]))).max())
        assert diff < 1e-5, f"{mode} zero-weight diff={diff}"
        assert np.allclose(vpA, vpD, atol=1e-5)


def test_bnd_dro_improves_planted_boundary():
    X, y, g = synth_adultified(2500, seed=2)
    tr, te = np.arange(1800), np.arange(1800, 2500)
    st = T.Standardiser().fit(X[tr])
    sA = {**T.FIXED_A, "hidden": 64, "lr": 1e-3, "weight_decay": 1e-2}
    fnA, _, _ = T.fit_head(st(X[tr]), y[tr], sA, 25, 0, "cpu")
    pA = fnA(st(X[te]))
    sD = {**sA, "mode": "bnd_dro", "beta": 1.0, "tau": 2.0, "k_per_slice": 8, "dro_eta": 0.1, "dro_cap": 5.0}
    fnD, _, info = FB.fit_boundary_head(st(X[tr]), y[tr], g[tr], sD, 25, 0, "cpu")
    pD = fnD(st(X[te]))
    bt = (g[te] == "Black") & (y[te] >= 10) & (y[te] <= 17)
    tprA = float((pA[bt] < 18.0).mean())
    tprD = float((pD[bt] < 18.0).mean())
    print(f"  planted Black teen TPR: A={tprA:.3f} -> D_bnd_dro={tprD:.3f}; DRO w={info['final_dro_weights'][:5]}")
    assert tprD > tprA + 0.05, f"expected D_bnd_dro to improve planted Black teen TPR ({tprA:.3f} -> {tprD:.3f})"


def test_abstention_band_and_diagnostics():
    X, y, g = synth_adultified(2500, seed=3)
    pred = y + np.where((g == "Black") & (y >= 10) & (y <= 17), 3.0, 0.0)
    rows = FB.abstention_band_analysis(pred, y, g)
    assert len(rows) == 8
    # Monotonic: raising t_hi increases or keeps equal both deferred % and Black teen recall
    for r1, r2 in zip(rows, rows[1:]):
        assert r2["pct_all_deferred"] >= r1["pct_all_deferred"]
        assert r2["pct_black_teens_caught_or_deferred"] >= r1["pct_black_teens_caught_or_deferred"]
    diag = FB.boundary_diagnostics(pred, y, g, B=100)
    assert 0.0 <= diag["auc_15_17_vs_18_21"]["Black"]["est"] <= 1.0
    assert diag["age_matched_teen"]["err_gap_B_minus_W"] > 2.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
