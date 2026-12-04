# Follow-up 5 robustness check (written 2026-12-03, before the run)

Follow-up 5 (`docs/FOLLOWUP_BOUNDARY_LOSS.md`) found gap reductions of 2.9-3.3 points vs `A_local`. Two things could explain part of that without a real fix:
1. `A_local` (gap 12.0) is the highest of any A rebuild (others 10.5-11.1), so the reduction may partly be A's seed noise.
2. The boundary loss may only move predictions below 18 more often (a threshold shift), not rank faces better.

## Design
- Seeds 0, 1, 2 (seed 0 repeats the original run; checks it reproduces on MPS). Each seed: A_local, D_bnd_plain, D_bnd_dro, D_cal, the original code and grids unchanged (`scripts/followup_boundary_loss.py`), tuned with the same seed.
- **Threshold control (race-free):** A's predictions with one global cutoff c, chosen so A flags the same share of all 18-21-year-olds (all races) as the D model does at 18. Paired gap reduction D vs A at cutoff c.
- **Paired Black AUC difference** (15-17 vs 18-21), D minus A, 2,000 bootstrap resamples that use the same images for both models.
- Script `scripts/followup5_robustness.py`; output `results/followups/boundary_loss_robustness.json` (aggregate only).

## Reading rules (fixed before the run)
- **Reduction holds across seeds:** paired reduction vs that seed's A has CI > 0 in at least 2 of 3 seeds AND the mean over seeds >= 2 points. Otherwise: "seed-dependent".
- **Better than a threshold shift:** paired reduction vs the threshold-matched A has CI > 0 in at least 2 of 3 seeds. If the CIs span 0: "the gain is what moving A's cutoff gives".
- **Better ranking for Black faces:** paired Black AUC difference CI > 0 in at least 2 of 3 seeds.
- Exploratory, outside the Holm family; unadjusted.

## Result (2026-12-03, MPS, torch 2.15.0, 7,010 s; `results/followups/boundary_loss_robustness.json`)
Seed 0 reproduced the original run exactly (A gap 12.0; D variants identical). A's gap over seeds 0/1/2: 0.120 / 0.116 / 0.109.

| Variant | Reduction vs A, seeds 0/1/2 (CI low end) | Mean | vs threshold-matched A (CI low end) | Black AUC diff (CI) | MAE vs A | Max adult FPR |
|---|---|---|---|---|---|---|
| D_bnd_plain | +2.9 (+0.8) / +2.6 (+0.2) / +2.5 (+0.9) | +2.7 | +2.8 (+0.7) / +3.1 (+0.6) / +2.8 (+1.1) | +0.043 [-0.002, 0.087] / +0.041 [-0.001, 0.087] / +0.060 [0.018, 0.103] | +0.07 to +0.30 | <= 1.1% |
| D_bnd_dro | +2.9 (+0.6) / +3.7 (+1.3) / +3.3 (+0.7) | +3.3 | +1.8 (-0.3) / +3.8 (+1.4) / +3.4 (+1.0) | +0.047 [0.003, 0.091] / +0.045 [0.002, 0.091] / +0.064 [0.026, 0.107] | +0.20 to +0.30 | <= 1.8% |
| D_cal | +3.3 (+1.3) / +4.3 (+1.8) / +1.7 (-0.2) | +3.1 | +2.4 (+0.5) / +4.7 (+2.3) / +2.0 (+0.1) | +0.018 [-0.020, 0.056] / +0.047 [0.004, 0.094] / +0.039 [0.001, 0.078] | +0.09 to +0.14 | <= 1.3% |

(points; reduction = A's gap minus the variant's gap.)

Reading by the rules above:
- **D_bnd_dro: passes all three** (reduction 3/3 seeds, mean 3.3; beats threshold-matched A 2/3; Black AUC 3/3).
- **D_cal: passes all three** (2/3, mean 3.1; 3/3; 2/3), but the least stable across seeds.
- **D_bnd_plain:** reduction 3/3 (mean 2.7) and beats threshold-matched A 3/3, but the Black AUC rule fails (1/3; the other two CIs touch 0).
- Costs: every adult FPR <= 1.8%, MAE <= +0.30 yr (limit +0.5), Black and White teen TPR both rise (other groups not checked). Black 18-19 FPR rises from 4-7% to 14-29%, toward White's 24-35% (A under-flagged Black 19-year-olds).
- Limits: the gap stays at 7.3-9.2 points (success criterion <= 3 not met); exploratory and unadjusted for 3 variants; all on MPS against a Mac-rebuilt A.
