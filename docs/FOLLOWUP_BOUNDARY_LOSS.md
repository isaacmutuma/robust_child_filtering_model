# Follow-up 5 (Exploratory Remedy): Age-18 Boundary Loss + Group DRO on Frozen CLIP (and Abstention-Band Analysis)

*Written 2026-12-03, before any run. Exploratory positive-fix follow-up outside the locked four-model Holm family (`E_inv`, `F1_1`, `F1_4`, `F2`): unadjusted paired CIs vs. A only; no changes to committed models or the executed submission notebook.*

## The observation it comes from

Every intervention targeting either "hide race" (`E_inv`, Follow-up 1, Follow-up 2 LEACE, `F2`) or late-block plain L1 fine-tuning (`F1_1`, `F1_4`) failed to narrow the White − Black minor detection gap (Holm *p* = 1.0 across all four; unified A5000 run: `A` 10.8 pts vs. `10.5–11.7` pts). Meanwhile:
1. Among all earlier models, capped Group DRO (`C2`, gap `9.5 pts`, Black − White age error `+1.65 yr`) and uncapped Group DRO (`C`, Black teen TPR `0.563`) were the only frozen-feature models to move in the right direction—because they directly upweighted `Black|10-17` in the loss instead of hiding race.
2. Plain L1 treats a 3-year error on a 13-year-old predicted as 16 (still flagged as a child) the same as a 3-year error on a 16-year-old predicted as 19 (missed child), and Black teenagers are only 0.5% of UTKFace (`126 / 23,705`).
3. Diagnostics (`results/followups/diagnostics.json`) showed a ranking gap at the boundary: distinguishing 15–17 vs. 18–21 has AUC `0.719` for Black faces vs. `0.805` for White faces, so Black-only threshold shifting (`A_thresh_black`, cutoffs `23.3–24.1`) inflates Black adult 20–59 FPR to `9.0%` and Black 18–19 FPR to `67.9%`.

Before investing GPU hours in **middle-block LoRA** (blocks `13–19`, where `layers.json` shows age sharpening and the gap peaking at `23.2 pts`), we first test whether **fixing the training loss itself** on frozen CLIP closes or narrows the gap—and identify the strongest fairness/boundary loss to carry into middle-block LoRA.

## Three sentences (course rule)

1. **What I wonder:** If we focus training directly on separating minors (`10–17`) from young adults (`18–25`) across the age-18 boundary for every race—instead of trying to hide race or minimizing plain L1 everywhere—can a head on frozen CLIP narrow the White − Black gap without inflating adult false alarms, and does it improve Black 15–17 vs. 18–21 ranking AUC?
2. **What I expect:** see Prediction below.
3. **What I change and what I keep fixed:** I change only the training loss (adding a decoupled stratified auxiliary boundary batch—16 teens `10–17` and 16 young adults `18–25` per race each step—computing either a Group-DRO age-18 boundary BCE loss or a one-sided teen over-estimation calibration penalty alongside plain L1 on the normal random batch). Everything else stays fixed: the exact UTKFace CLIP ViT-L/14 embeddings, 5 folds (seed 0), MLP architecture (`hidden=512`), `Standardiser`, `worst_group_v3` selection rule, single `< 18` threshold with **zero race labels at test time**, and evaluation against A.

## Prediction (Isaac's, 2026-12-03, before the run)

**Loss 2 (`D_bnd_dro`, age-18 boundary BCE + Group DRO) is our best bet at fixing the gap:** because we do not care about predicting a 13-year-old as 16, focusing training energy directly on separating minors from young adults at the age-18 boundary should improve separation and narrow the gap more than calibration or earlier frozen-feature fixes.

## Design

All variants use the exact same frozen CLIP embeddings, 5 folds, `Standardiser`, `refA`, and `worst_group_v3` tuning rule (`<= 5%` adult 20–59 FPR, `<= A + 2 pts`, `MAE <= A + 0.5 yr`, no group TPR drop `> 2 pts`):

| Variant | Training loss (main batch 256 random + aux stratified boundary batch) | Role |
|---|---|---|
| **`D_bnd_plain`** | `L1(main) + beta * BCE_at_18(aux)` (equal group weight across races) | Ablation: boundary loss without Group DRO |
| **`D_bnd_dro` (primary)** | `L1(main) + beta * DRO_BCE_at_18(aux)` (exponentiated-gradient Group DRO over `(race, child/adult)` on the boundary batch, capped like `C2`) | Tests focusing gradient directly on the worst-performing race/boundary slices (`10–17` vs `18–25`) |
| **`D_cal`** | `L1(main) + lam * mean_g ReLU(mean_err_{g, 10-17})^2` (+ young-adult over-flagging guard on `18–25`) | Tests direct signed minor over-estimation calibration vs. boundary classification |

- **Boundary BCE formulation:** $p(\text{child}) = \sigma((18 - \hat{y}) / \tau)$ with temperature $\tau = 2.0$ years; target $t = \mathbb{1}[y < 18]$. Crossing 18 in either direction (`16 -> 19` or `19 -> 17`) incurs strong gradient; staying on the right side (`13 -> 16`) incurs minimal gradient.
- **Auxiliary boundary batch:** Every step samples `k = 16` teenagers (`10–17`) and `k = 16` young adults (`18–25`) per race (with replacement if a training-fold race slice has `< 16` examples; never touching validation/test folds), while the main L1 loss stays on the unshifted random mini-batch of 256 so overall age calibration and adult FPR stay intact. *(Implementation note, logged 2026-12-04: the executed grid in `scripts/followup_boundary_loss.py` used `k_per_slice = 8` — 80 auxiliary images per step, seeing each training Black teen ~6× per epoch at batch size 256.)*
- **Control check (unit-tested before running):** `beta = 0` / `lam = 0` reproduces plain `fit_head` exactly.
- **Step 3 (race-free system-level abstention band):** On Model A and the best Step-1 model, sweep upper deferral cutoffs $t_{\text{hi}} \in \{18, 19, 20, 21, 22, 23, 24, 25\}$ where `< 18` = auto-child, `> t_hi` = auto-adult, and `[18, t_hi]` = uncertain / conservative-filter band; report teen coverage/recall (Black & White), Black 18–19 and 20–59 FPR if `[18, t_hi]` is conservatively filtered, and fraction of all images deferred—using **zero race labels at test time**.

## How the result will be read (fixed before the run)

- **Substantial progress on frozen CLIP:** gap reduction CI excludes 0 with gap `<= 0.06` (≥ ~4–5 pt drop), adult 20–59 FPR `<= 0.05`, MAE within `+0.5 yr` of A, AND Black 15–17 vs. 18–21 boundary AUC improves meaningfully over A (`0.719`).
- **Partial gain / frozen-CLIP ceiling:** gap shrinks modestly (or Black teen TPR rises) but hits the adult-FPR / 18–19-FPR / `0.719` AUC wall → confirms frozen CLIP itself cannot cleanly separate Black teens from young adults even with an optimal boundary loss, and identifies the exact winning loss to plug into **Step 2: Middle-Block LoRA (blocks `13–19`)**.
- **No gain:** gap reduction CI includes 0 → confirms changing the head loss alone is insufficient and motivates middle-block representation editing.

## Intuition: Why Changing Only the Loss Works — and What the "Frozen-CLIP Ceiling" Means

Every face image (whether a 5-year-old, a 16-year-old, or a 65-year-old) passes through frozen CLIP and becomes a single `768`-number vector. Think of those `768` numbers as **768 visual dials/clues** extracted from the face:
- **Loud, global lifespan clues** (wrinkles, grey hair, baby head-to-body ratio, adult bone structure) — accurate for separating 5 vs. 25 vs. 65 across *everyone*.
- **Subtle teen-vs-young-adult clues** (cheek fullness, subtle jawline maturity, minor skin/eye proportions) — useless for separating a 35-year-old from a 55-year-old, and only helpful right around ages `15–21`.

The MLP head "uses" or "ignores" directions in those `768` numbers via its learned first-layer weights (large weight = listens to that clue; near-zero weight = ignores it):
1. **Why Model A under-used the teen boundary clues:** About 80% of UTKFace is adults (`18–116`), where age errors are large (5–15 years), while Black teens (`10–17`) are only `0.5%` (`126 / 23,705` — 1 in 200 photos). In plain L1 training, ~255 images per batch vote for loud `0–116` global clues (especially cues that work best on White faces, 42% of UTKFace) and only ~1 image votes for separating a Black 16-year-old from a Black 20-year-old. Meanwhile, `weight_decay` and early stopping suppress weights that barely move overall MAE.
2. **What "squeezing out" the 768 numbers at age 18 means:** Think of the frozen `768`-D vector as a fixed photograph and the MLP head as where you point a magnifying glass. Feeding a balanced `10–17` vs. `18–25` boundary batch every step and penalizing crossing 18 forces the head to turn up its weights on **every** direction already inside those frozen `768` numbers that separates minors from young adults.
3. **What the "frozen-CLIP ceiling" means:** Even after the head squeezes out all useful boundary signal recorded in the frozen `768`-D vectors, it still cannot separate two faces (e.g., a Black 16-year-old and a Black 20-year-old) if **frozen CLIP itself blurred or discarded those fine visual cues before outputting the `768` numbers**. Breaking past that ceiling requires refocusing the visual lens itself — editing CLIP's middle blocks (`13–19`, where `results/followups/layers.json` shows age features forming).

## Results (2026-12-03, MPS, `results/followups/boundary_loss.json`)

All three remedies ran on the SHA-verified UTKFace CLIP ViT-L/14 embeddings (`23,705` images, 5 folds, seed 0, `2278.4s` total), with **zero race labels at test time**, a single `< 18` threshold, **zero levelling down** (White teen TPR rose for all three), adult `20–59` FPR `<= 1.1%` (cap `5%`), and MAE within `+0.07–0.20 yr`:

| Condition | W−B Gap (95% CI) | Reduction vs `A_local` (95% CI, *p*) | Teen TPR B / W (`10–17`) | Age-Matched Teen Gap / B−W Err | Black AUC (`15–17 vs 18–21`) | White AUC | Max Adult FPR (`20–59`) | Black `18–19` FPR | MAE (`Δ` vs A) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`A_local`** | `12.0 pts` `[8.6, 15.2]` | — | `0.468 / 0.816` | `21.9 pts` / `+2.62 yr` | `0.722` `[0.646, 0.788]` | `0.799` | `0.5%` | `3.6%` | `4.43` |
| **`D_bnd_plain`** | **`9.1 pts`** `[5.8, 12.4]` | **`+2.9 pts` `[+0.8, +5.1]`, `p = 0.004`** | `0.587 / 0.832` | `15.0 pts` / **`+1.60 yr`** | **`0.765`** `[0.691, 0.825]` | `0.822` | **`0.7%`** | **`14.3%`** | **`4.50` (`+0.07`)** |
| **`D_bnd_dro`** | **`9.1 pts`** `[5.7, 12.4]` | **`+2.9 pts` `[+0.6, +5.4]`, `p = 0.007`** | **`0.611`** `/ 0.839` | **`13.3 pts`** / `+1.71 yr` | **`0.769`** `[0.701, 0.830]` | **`0.832`** | `1.0%` | `21.4%` | `4.63` (`+0.20`) |
| **`D_cal`** | **`8.6 pts`** `[5.5, 11.5]` | **`+3.3 pts` `[+1.3, +5.5]`, `p = 0.001`** | `0.595 / 0.856` | `16.9 pts` / `+1.84 yr` | `0.740` `[0.668, 0.806]` | `0.823` | `1.1%` | `17.9%` | `4.52` (`+0.09`) |

- **Key reading (across all 4 frozen runs — 3 Mac MPS seeds + 1 A5000 CUDA run):**
  1. **Partial gain on frozen CLIP, with cross-seed / cross-device variance:** On the 3 Mac MPS seeds (`results/followups/boundary_loss.json` & `boundary_loss_robustness.json`), `D_bnd_dro` cut the W−B gap by **`+2.9 / +3.7 / +3.3 pts`** (mean `+3.3 pts`, beating `A_local` on 3/3 seeds and lifting Black `15–17 vs 18–21` AUC by `+0.045` to `+0.064` on 3/3 seeds). However, when retrained on the RTX A5000 in Follow-up 6 (`results/followups/midblock_lora.json`), the same frozen models showed a weaker gap reduction: **`D_bnd_dro_frozen` gave `+0.8 pts` (`[-1.1, +2.8]`, `p = 0.183`, gap `9.6` vs. `A_rebuilt` `10.5`)** and **`D_bnd_plain_frozen` gave `+1.7 pts` (`[-0.5, +3.9]`, `p = 0.060`, gap `8.8`)**, though both still lifted Black teen TPR (`0.484 → 0.587`) and Black boundary AUC (`0.693 → 0.731 / 0.744`). Across all 4 frozen runs (`D_bnd_dro`: `+2.9 / +3.7 / +3.3 / +0.8 pts`), the boundary objective reliably improves Black boundary ranking and teen recall without race labels at test time, while gap reductions vary across seeds and hardware.
  2. **Residual gap under this loss family and MLP head:** Even with this boundary loss on the 512-unit MLP head, the W−B gap remains `8.6–9.6 pts` and Black boundary AUC (`0.744–0.769`) still trails White (`0.829–0.832`). One loss family on one MLP head does not prove an absolute ceiling for frozen CLIP, but it leaves a large gap under this setup.
  3. **Step 3 race-free abstention band (`[18, 22]`, `3.6%–4.4%` of images deferred):** Black teen coverage rises from `70.6%` (`A_local`) to `74.6%` (`D_bnd_plain`, Black adult `20–59` `4.53%`), `75.4%` (`D_bnd_dro`), and `79.4%` (`D_cal`).
  4. **Next step:** Carry the boundary BCE loss (`D_bnd_plain` / `D_bnd_dro`) into **Follow-up 6: Middle-Block LoRA (`blocks 13–19`)** (`docs/FOLLOWUP_MIDBLOCK_LORA.md`).

## Ethics and data

Frozen CLIP embeddings and folds only (no images opened, no per-image outputs committed). Aggregate results saved to `results/followups/boundary_loss.json`.
