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

---

## Result (Stage 1, Fold 0 — 2026-12-04, RTX A5000, commit `d79c540`, `dirty: false`, `6946.9 s`)

Result file: `results/timing/midblock_lora_rerun_k2_folds0.json` (SHA-256 `80508db92a8e3debe672b5924f9abf5f4a4a61f8c3d92f26bd5eb6ea85ff3b6e`). Frozen references reproduced follow-up 6 identically (`A_rebuilt` gap 10.5 pts, MAE 4.39; `D_bnd_plain_frozen` 8.8 pts, MAE 4.59; `D_bnd_dro_frozen` 9.6 pts, MAE 4.66).

| Condition (`k = 2`, `dro_eta = 0.025`, `betas = {0.1, 0.3}`) | Chosen | `beta = 0.1` `tr_Bteen` (ep 1–5) | `beta = 0.1` `va_Bteen` (ep 1–5) | `beta = 0.1` `va_wg` (ep 1–5) | `beta = 0.1` `va_BAUC` (ep 1–5) | Fold-0 Test MAE |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| **`M_bnd_plain_k2`** | `beta = 0.1 × 1 ep` | `0.671, 0.921, 0.974, 0.974, 0.987` | **`0.760`**, `0.680, 0.680, 0.720, 0.680` | **`0.885`**, `0.862, 0.863, 0.874, 0.863` | `0.750, 0.730, 0.741,` **`0.756`**, `0.712` | `4.42` |
| **`M_bnd_dro_k2`** *(primary)* | `beta = 0.1 × 1 ep` | `0.737,` **`1.000`**, `1.000, 0.987, 1.000` | **`0.760`**, `0.680, 0.640, 0.720, 0.720` | **`0.885`**, `0.863, 0.852, 0.874, 0.874` | `0.721, 0.723, 0.739,` **`0.771`**, `0.701` | `4.46` |

*(At `beta = 0.3`: `M_bnd_dro_k2` reached `tr_Bteen = 0.908 → 0.987 → 1.000` with `va_Bteen` flat at `0.720`; `M_bnd_plain_k2` reached `0.816 → 0.934 → 1.000` with `va_Bteen` peaking at epoch 1 `0.720`. Fold-0 CLS attention shift at epoch 1 showed no Black − White difference for either model: `M_bnd_plain_k2` `+0.0006 [-0.0031, +0.0050]`, `M_bnd_dro_k2` `+0.0016 [-0.0025, +0.0063]`.)*

### Pre-Set Stage 1 Reading Verdict: **Small data is the limit — STOP (do not run Stage 2)**

- **Prediction verdict:** Isaac's optimistic prediction (*validation Black-teen TPR keeps rising past epoch 1, peaking at epoch 3+*) was **wrong** by the pre-set Stage 1 rule.
- **Controlled confirmation of the data limit:** Even after cutting Black-teen reuse 4× (`24× → 6×/epoch`, `k = 2`, `dro_eta = 0.025`) and allowing inner-fold `beta` tuning (both models selected `beta = 0.1`), `M_bnd_dro_k2` still reached **`tr_Bteen = 1.000` by epoch 2** and validation Black-teen TPR (`0.760`) & worst-group TPR (`0.885`) still peaked on **epoch 1**. Per the pre-set gate, Stage 2 is not run (saving 15–20 GPU hours), and follow-up 6's "small-sample memorization / data-limited" explanation now holds with both `beta` and reuse rate controlled. *(Secondary observation: validation Black boundary AUC nudged upward through epoch 4 — `0.771` on `M_bnd_dro_k2`, `0.756` on `M_bnd_plain_k2` — before falling, even as binary `< 18` threshold TPR peaked at epoch 1.)*

## Result, stage 1 (2026-12-04, RTX A5000, commit d79c540, dirty false, 6,947 s; `results/timing/midblock_lora_rerun_k2_folds0.json`)

Fold 0 only (tuning on 3 folds, validation fold 1 with 25 Black teenagers aged 10-17). Settings as planned: k 2, dro_eta 0.025, batch 64, lr 1e-4, beta tuned over {0.1, 0.3}.

| Condition | Chosen | Training Black-teen TPR, epochs 1-5 (beta 0.1) | Validation Black-teen TPR, epochs 1-5 (beta 0.1) | Validation Black AUC 15-17 vs 18-21, epochs 1-5 | Fold-0 test MAE |
|---|---|---|---|---|---|
| `M_bnd_dro` | beta 0.1, 1 epoch | 0.74, 1.00, 1.00, 0.99, 1.00 | 0.76, 0.68, 0.64, 0.72, 0.72 | 0.721, 0.723, 0.739, 0.771, 0.701 | 4.46 |
| `M_bnd_plain` | beta 0.1, 1 epoch | 0.67, 0.92, 0.97, 0.97, 0.99 | 0.76, 0.68, 0.68, 0.72, 0.68 | 0.750, 0.730, 0.741, 0.756, 0.712 | 4.42 |

With beta 0.3, both models chose epoch 5 by v3, but their best validation worst-group TPR (0.874) was below beta 0.1 at epoch 1 (0.885), so beta 0.1 x 1 epoch won in both. Training Black-teen TPR reached 1.00 by epoch 3 for every beta. Fold-0 CLS attention shift, Black - White: plain +0.0006 [-0.0031, +0.0050], DRO +0.0016 [-0.0025, +0.0063] (both CIs span 0).

**Reading by the pre-set stage 1 rule: "small data is the limit" -> do not run stage 2.** Validation Black-teen TPR is highest at epoch 1, and training Black-teen TPR reaches ~1.00 within 2 epochs even at the matched reuse rate (DRO 1.00 at epoch 2; plain 0.92 at epoch 2, 0.97 at epoch 3). Isaac's prediction (validation keeps rising past epoch 1; stage 2 beats frozen D) was wrong on the first part; the second part was not tested.

**Limits of this reading (written after the run):**
- The validation signal is small. 25 Black teenagers means 0.76 / 0.72 / 0.68 / 0.64 = 19 / 18 / 17 / 16 people, so the "decline" after epoch 1 is 1-3 teenagers, and the curve is best described as flat (0.64-0.76) rather than clearly falling. The strong signal is the training side: with each Black teenager seen ~6 times per epoch, as in frozen D, the LoRA model still fits every training Black teenager within 2-3 epochs, with no matching gain on unseen ones.
- Validation Black AUC peaks at epoch 4 for DRO (0.771 vs 0.721 at epoch 1; ~17 positives, so also noisy); the v3 rule selects on worst-group TPR, not AUC.
- One fold, one seed. "Data-limited" here means: more LoRA training on these ~75 Black teenagers does not improve detection of new ones, with the reuse rate controlled. It does not separate "too few Black teenagers" from "middle-block LoRA adds nothing for this boundary"; both predict a flat validation curve. Testing that needs more Black teenagers with exact ages (paper roadmap).
