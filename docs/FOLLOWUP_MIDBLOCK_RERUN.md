# Follow-up 7 (exploratory): fair rerun of middle-block LoRA (blocks 13-19) against frozen CLIP

*Written 2026-12-04, before any run. Exploratory, outside the locked four-model Holm family (`E_inv`, `F1_1`, `F1_4`, `F2`); unadjusted paired CIs. It changes no committed model, result or the executed submission notebook. Paper work: not needed for the 17 Dec class submission.*

## The observation it comes from

Follow-up 6 (`docs/FOLLOWUP_MIDBLOCK_LORA.md`, `results/followups/midblock_lora.json`) found that middle-block LoRA with the group-DRO boundary loss (`M_bnd_dro`) did not beat the same loss on frozen CLIP (`D_bnd_dro_frozen`): +1.1 points [-0.8, +3.0], p 0.136. The code review (4 Dec) found that the two sides were not trained under equal conditions:

1. **Different settings.** Frozen D tuned the boundary weight beta over {0.1, 0.3, 1, 3} (it mostly chose 0.1) and the learning rate. M used a fixed beta of 0.3.
2. **Four times more reuse of the rarest faces.** Every step adds 8 boundary images per race and side. With D's batch of 256 that is about 56 steps per epoch, so each of the ~75 Black teenagers in a tuning fold is seen about 6 times per epoch. With M's batch of 64 it is about 222 steps, so about 24 times per epoch. M_bnd_dro's training Black-teen TPR reached 0.88 after epoch 1 and 1.00 after epoch 2, while validation Black-teen TPR peaked at epoch 1 (0.76) and fell to 0.64-0.68. Rule v3 stopped at epoch 1 in 3 of 5 folds, so the LoRA adapters barely trained.

So follow-up 6 cannot tell "the middle blocks do not help" apart from "M was trained too hard on too few faces". (Checked and ruled out: A's head having already fit those faces; A's training-set Black-teen TPR is 0.49-0.55.)

## Three sentences (course rule)

1. **What I wonder:** If middle-block LoRA gets the same boundary-loss dose as frozen CLIP (the same reuse of each Black teenager per epoch, and beta chosen on the validation fold), does it narrow the White - Black gap more than the frozen version, or does it still overfit after one epoch?
2. **What I expect:** see Prediction below.
3. **What I change and what I keep fixed:** I change three settings of M only: boundary images per race and side per step 8 -> 2 (`--k-per-slice 2`, so the ratio to the main batch is 2:64 = 8:256 as in D and each Black teenager is seen ~6 times per epoch), the DRO step size 0.1 -> 0.025 (`--dro-eta 0.025`, about the same weight movement per epoch as D: 222 x 0.025 ~ 56 x 0.1), and beta is tuned over {0.1, 0.3} together with the epoch by rule v3 (`--betas 0.1,0.3`). Everything else stays as in follow-up 6: the pinned UTKFace data and CLIP ViT-L/14 weights (QuickGELU), 5 folds (seed 0), LoRA on q/k/v of blocks 13-19 (rank 4, alpha 8, dropout 0.1), lr 1e-4, weight decay 1e-2, batch 64, <= 10 epochs, the head initialised from A, rule v3, a single < 18 cutoff with no race labels at test time, and A and the frozen D models rebuilt on the same GPU (unchanged settings, so they reproduce follow-up 6's references).

## Prediction (Isaac's, recorded 2026-12-04 before the run)

With matched reuse (`k = 2`) and `beta` tuning, validation Black-teen TPR will keep rising past epoch 1 (peaking at epoch 3+) and `M_bnd_dro_k2` will beat frozen `D_bnd_dro_frozen` with a CI above 0.

## Design

| Condition | Trainable | Loss | Settings | Role |
|---|---|---|---|---|
| `A_rebuilt` | head (frozen CLIP) | L1 | as follow-up 6 | paired baseline, same GPU |
| `D_bnd_plain_frozen`, `D_bnd_dro_frozen` | head (frozen CLIP) | L1 + beta x boundary BCE (plain / DRO) | as follow-up 6 (grid incl. beta, batch 256, k 8, eta 0.1) | frozen references |
| `M_bnd_plain_k2` | LoRA 13-19 + head | L1 + beta x boundary BCE | k 2, beta tuned {0.1, 0.3} | rerun, plain boundary loss |
| `M_bnd_dro_k2` | LoRA 13-19 + head | L1 + beta x DRO boundary BCE | k 2, eta 0.025, beta tuned {0.1, 0.3} | rerun, primary |

In the output JSON the two rerun conditions keep the script's names `M_bnd_plain` and `M_bnd_dro`; the `_k2` names here refer to them inside the tagged file `midblock_lora_rerun_k2*.json`. `M_plain_L1` is not rerun: it has no boundary loss, so none of the changed settings apply to it (follow-up 6's result stands).

**Stage 1 (fold 0 only, ~3-4 h on the A5000).** Diagnostic, not a gap test (5 folds are needed for the paired bootstrap):

```
bash scripts/server_midblock_run.sh <GPU> --configs M_bnd_plain,M_bnd_dro \
     --betas 0.1,0.3 --k-per-slice 2 --dro-eta 0.025 --tag rerun_k2 \
     --plan docs/FOLLOWUP_MIDBLOCK_RERUN.md --folds 0
```

Output: `results/timing/midblock_lora_rerun_k2_folds0.json` (checkpoints `ckpt__<name>_rerun_k2__fold0.npz`, so follow-up 6's files are never overwritten).

**Stage 2 (all 5 folds, ~15-20 h).** Same command without `--folds 0` (add `--resume` to reuse fold 0). Output: `results/followups/midblock_lora_rerun_k2.json`. Run it only if stage 1 passes its rule below.

Code: `scripts/followup_midblock_lora.py` gained `--betas`, `--k-per-slice`, `--dro-eta`, `--tag` and `--plan` (4 Dec). With none of them given, the script gives predictions identical to the committed follow-up 6 code (`tests/test_followup_midblock_lora.py::test_default_options_reproduce_committed_run`, which runs the git HEAD version side by side). Beta tuning reuses the frozen D procedure: every (beta, epoch) pair is scored on the inner fold with rule v3 and the best is refit on all four training folds. Trial i uses seed `SEED + 1000k + i`, so trial 0 has the original seed.

## How the result will be read (fixed before the run)

**Stage 1 (fold 0; per-epoch training and validation curves, chosen beta and epoch):**
- **Reuse was the problem:** for `M_bnd_dro_k2`, validation Black-teen TPR is highest after epoch 1 (chosen epoch >= 3), and training Black-teen TPR does not reach 1.00 by epoch 2. -> run stage 2.
- **Small data is the limit:** validation Black-teen TPR still peaks at epoch 1 and training reaches ~1.00 within 2 epochs even at k 2. -> do not run stage 2; this supports the "data-limited" reading of follow-up 6, now with the reuse rate controlled.
- In between (peak at epoch 2): run stage 2 only if Isaac decides to.

**Stage 2 (5 folds; paired bootstrap, 2,000 resamples, vs `A_rebuilt` and vs the matching frozen D):**
- **Middle blocks help beyond frozen CLIP:** `M_bnd_dro_k2` (or `M_bnd_plain_k2`) beats its frozen D with the paired gap-reduction CI above 0, Black 15-17 vs 18-21 AUC higher than frozen D's, every tested group's adult (20-59) FPR <= 5% and <= A + 2 points, MAE <= A + 0.5 yr.
- **Same as frozen CLIP:** beats `A_rebuilt` but the CI vs frozen D spans 0. With matched reuse and tuned beta, this is a fair "the middle blocks add nothing measurable here".
- **Worse than frozen CLIP:** CI vs frozen D below 0.
- Two M conditions are compared against two references: report them as exploratory and unadjusted, and do not call one p < 0.05 significant on its own.

## Ethics and data

The same as follow-up 6: UTKFace images and the token cache stay only in the server scratch folder (`~/midblock_work`, deleted after the run). Only aggregate results are committed; no images, embeddings or per-image predictions. The server account is shared with another student, so delete the scratch folder right after downloading the JSON.
