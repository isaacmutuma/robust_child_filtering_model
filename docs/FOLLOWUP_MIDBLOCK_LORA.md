# Follow-up 6 (Exploratory Remedy, Step 2): Middle-Block LoRA (Blocks 13–19) + Age-18 Boundary Loss

*Written 2026-12-03, before any run. Exploratory positive-fix follow-up outside the locked four-model Holm family (`E_inv`, `F1_1`, `F1_4`, `F2`): unadjusted paired CIs vs. `A_rebuilt` (and vs. frozen-CLIP `D_bnd_plain` / `D_bnd_dro` on the same CUDA device); no changes to committed models or the executed submission notebook.*

---

## Plain-English Intuition (Read This Anytime You Revisit This Experiment)

### 1. Why the two previous findings lock together
Earlier fine-tuning (`F1_1`, `F1_4`, `F2`) failed to close the gap (`p_holm = 1.0`) for **two stacked reasons**:
1. **Wrong loss ("what gradient we sent"):** Plain L1 across ages `0–116` puts ~199 votes on non-Black-teens (mostly adults `20–80`) for every 1 vote on a Black teenager (`126 / 23,705 = 0.5%` of UTKFace). Follow-up 5 (`docs/FOLLOWUP_BOUNDARY_LOSS.md`) proved that switching to a dedicated **age-18 boundary BCE loss** (`D_bnd_plain` / `D_bnd_dro`) immediately cuts the W−B gap by `2.9 pts` (`12.0 → 9.1 pts`, `p = 0.004–0.007`), lifts Black teen TPR (`46.8% → 58.7–61.1%`), and lifts Black `15–17 vs 18–21` ranking AUC (`0.722 → 0.765–0.769`) — proving there *was* unused boundary signal sitting inside frozen CLIP's `768` numbers.
2. **Wrong blocks ("where we sent that gradient"):** Even after squeezing every drop of boundary signal out of frozen CLIP's `768` numbers, the head hits a **frozen-CLIP ceiling** (`~9.1 pts` gap; Black AUC `0.769` still trails White `0.832` by `6.3 pts`) because frozen CLIP itself blurred or discarded fine teen-vs-young-adult visual cues on Black faces *before* producing the `768`-D embedding. Follow-up 3 (`results/followups/layers.json`) pinpointed **exactly where** CLIP builds age and creates the gap:

| CLIP ViT-L/14 Depth (CLS token) | Overall Age MAE | White Teen TPR (`10–17`) | Black Teen TPR (`10–17`) | W−B Gap | What CLIP is doing |
|---|---:|---:|---:|---:|---|
| **Blocks `1–13`** *(0-idx `0–12`)* | `11.12 → 7.94 yr` | `17% → 40.1%` | `14% → 22.2%` | `8.6–20.0 pts` | Low/mid visual features; fine age is not formed yet |
| **Blocks `14–19`** *(0-idx `13–19`)* | **`7.94 → 4.81 yr`** | **`40.1% → 69.6%`** *(+29.5!)* | **`22.2% → 23.8–36.5%`** *(stalls!)* | **Peaks at `23.2 pts`** *(block 18)* | **Age-sharpening engine:** CLIP builds teen-vs-adult cues cleanly for White faces, poorly for Black faces |
| **Blocks `20–24`** *(0-idx `20–23`, where `F1_4`/`F2` lived)* | `4.81 → 4.72 yr` *(flat)* | `69.6% → 73.7%` | `37.3% → 47.6%` | `11.4 → 10.4 pts` | **Too late:** `88.7%` of the final gap is already baked in before `F1_4` even receives the tokens |

### 2. What the LoRA adapter actually puts inside blocks `13–19`
Each CLIP ViT-L/14 transformer block (`0..23`) takes `257` tokens (`1` CLS summary token + `256` `16×16` face-patch tokens, width `d = 1024`) and computes self-attention via one packed projection matrix $W \in \mathbb{R}^{3072 \times 1024}$ producing Queries ($Q$), Keys ($K$), and Values ($V$).

Using `src/lora_clip.py` (`LoRAAttention` + `add_lora`), we freeze **100% of CLIP's original weights** (blocks `0–12`, the original $W$ inside `13–19`, all MLPs, blocks `20–23`, and `proj`) and insert two tiny trainable matrices inside `blk.attn` for each block $i \in \{13, 14, 15, 16, 17, 18, 19\}$:

$$\text{QKV} = \underbrace{W x + b}_{\text{frozen CLIP}} \;+\; \underbrace{\frac{\alpha}{r}\, B\,(A\,\text{dropout}(x))}_{\text{trainable LoRA adapter}}$$

- **`lora_A`** (shape `r × 1024`, Kaiming init): compresses each `1024`-D face-patch token into a tiny `r`-dimensional bottleneck — picking which visual features to adjust.
- **`lora_B`** (shape `3072 × r`, **initialized to exact zero**): expands those `r` numbers back into `ΔQ`, `ΔK`, and `ΔV`:
  - **`ΔQ`, `ΔK`** adjust **attention routing** — which face patches (eyes, cheeks, jawline, proportions) attend to each other and feed into the CLS token during blocks `13–19`.
  - **`ΔV`** adjusts **what visual features get extracted** from those attended patches before entering frozen blocks `20–23`.
- **Zero-start guarantee:** Because `lora_B = 0` at step 0, the model starts **bit-identical to Model A**; every change comes purely from training.
- **Tiny parameter budget (overfitting guardrail):** With `rank = 4`, `alpha = 8`, each block adds `16,384` parameters → **`114,688` total LoRA params across all 7 blocks `13–19`** (`< 0.04%` of CLIP's `304M` vision weights), regularized with `weight_decay = 1e-2`, `lora_dropout = 0.1`, and `worst_group_v3` early stopping (`<= 10` epochs).
- **Stored-token shortcut + backprop through frozen `20–23`:** Blocks `0..12` never change, so we compute and cache `tokens_before(visual, images, start=13)` once (`~12.5 GB` fp16 memmap on server). Each training step runs `tokens_b13 → blocks 13–19 (LoRA) → blocks 20–23 (frozen) → ln_post + proj → L2 + Standardiser → head → loss`. Even though blocks `20–23` have frozen weights, PyTorch backpropagates gradients straight back through them into `lora_A` and `lora_B` inside blocks `13–19`.
- **Split-pass gradient accumulation (exact math, half peak VRAM):** Main batch `L1` and stratified auxiliary boundary batch `beta * boundary_loss` run as two separate forward+backward passes before `scaler.step(opt)`. This produces mathematically identical gradients to `(loss_main + loss_aux).backward()` while keeping peak GPU memory small (~6–8 GB).

---

## Three sentences (course rule)

1. **What I wonder:** If we combine Follow-up 5's winning age-18 boundary loss (`D_bnd_plain` / `D_bnd_dro`) with tightly regularized LoRA adapters placed specifically in CLIP's age-forming middle blocks (`13–19`)—instead of late blocks (`20–23`) with plain L1—can CLIP reshape its `768`-D embedding space to break past the frozen-CLIP ceiling (`~9.1 pts` gap, Black boundary AUC `0.769`) without overfitting the ~100 Black teens per fold or inflating adult FPR?
2. **What I expect:** see Prediction below.
3. **What I change and what I keep fixed:** I change only the LoRA block window (blocks `13–19`, `start = 13`, tight `rank = 4`, `weight_decay = 1e-2`) and the training loss (comparing plain L1 ablation `M_plain_L1` vs. boundary BCE `M_bnd_plain` vs. Group-DRO boundary BCE `M_bnd_dro`). Everything else stays fixed: the exact pinned UTKFace dataset & CLIP ViT-L/14 weights, 5 folds (seed 0), Model A's head initialization + `Standardiser`, `worst_group_v3` epoch selection, single `< 18` threshold with **zero race labels at test time**, and paired bootstrap evaluation on the same CUDA device against both `A_rebuilt` and frozen-CLIP `D_bnd_plain` / `D_bnd_dro`.

## Prediction (Isaac's, 2026-12-03, before the run)

I expect the LoRA adapter in blocks `13–19` to change and update those blocks well enough to encode the visual information needed to separate Black teens (`10–17`) from Black young adults (`18–25`) near the age-18 boundary—breaking past the frozen-CLIP ceiling (`~9.1 pts` gap, Black boundary AUC `0.769`).

---

## Design (Clean 3-Condition Ablation + Frozen Baselines on Same GPU)

All conditions share the exact same CUDA device, UTKFace `tokens_b13.f16` cache, 5 folds (seed 0), `worst_group_v3` epoch selection, and `BootPlan`:

| Condition | Trainable weights | Training loss | Scientific role |
|---|---|---|---|
| **`A_rebuilt`** | Frozen CLIP + MLP head | Plain L1 | Same-GPU paired baseline |
| **`D_bnd_plain_frozen`** | Frozen CLIP + MLP head | `L1 + beta * BCE_at_18` (`beta = 0.3`) | Same-GPU frozen-CLIP ceiling reference (clean Pareto) |
| **`D_bnd_dro_frozen`** | Frozen CLIP + MLP head | `L1 + beta * DRO_BCE_at_18` (`beta = 0.3`) | Same-GPU frozen-CLIP ceiling reference (max Black teen recall) |
| **`M_plain_L1`** | LoRA `r=4` in blocks `13–19` + head | Plain L1 only (`beta = 0`) | **Ablation:** isolates moving LoRA to `13–19` without boundary loss |
| **`M_bnd_plain`** | LoRA `r=4` in blocks `13–19` + head | `L1 + beta * BCE_at_18` (`beta = 0.3`) | **Primary (clean Pareto):** middle-block LoRA + boundary BCE |
| **`M_bnd_dro`** | LoRA `r=4` in blocks `13–19` + head | `L1 + beta * DRO_BCE_at_18` (`beta = 0.3`) | **Primary (max recall):** middle-block LoRA + Group-DRO boundary BCE |

- **Hyperparameters (regularized for small Black-teen slice):** `rank = 4`, `alpha = 8`, `lora_dropout = 0.1`, `lr = 1e-4`, `weight_decay = 1e-2`, `batch_size = 64`, `max_epochs = 10`, `tau = 2.0`, `beta = 0.3`, `k_per_slice = 8` (80-image stratified aux batch per step: 8 teens `10–17` + 8 young adults `18–25` per race), `dro_eta = 0.1`, `dro_cap = 5.0`.
- **Diagnostics recorded for every condition:**
  - Stratified W−B gap + paired 95% CIs vs. **`A_rebuilt`** AND vs. **`D_bnd_plain_frozen`** / **`D_bnd_dro_frozen`**
  - Black & White `15–17 vs 18–21` boundary AUC (95% CI), Black `18–19` FPR, adult `20–59` FPR, age-matched teen gap & signed error
  - **Overfitting diagnostic:** per-epoch `train` vs. `val` MAE, `train` vs. `val` Black teen TPR, and `val` Black boundary AUC
  - **Mechanism check:** fold-0 last-block CLS attention shift (`total variation`, Black vs. White teens + paired bootstrap CI)
  - **Step 3 race-free abstention band** sweep (`t_hi = 18..25`)
  - **Atomic per-fold + per-condition checkpointing** with `--resume` and `--folds 0` timing mode.

## How the result will be read (fixed before the run)

- **Breaks the frozen-CLIP ceiling (strong win):** `M_bnd_plain` or `M_bnd_dro` beats **both** `A_rebuilt` AND its matched frozen-CLIP ceiling (`D_bnd_*_frozen`) with paired gap-reduction CI excluding 0 (e.g., gap drops to `<= 6–7 pts`), Black `15–17 vs 18–21` AUC rises above frozen `0.769`, adult `20–59` FPR stays `<= 5%`, MAE stays within `+0.5 yr` of `A`, and train-vs-val curves show genuine generalization.
- **Matches frozen CLIP / data-limited:** `M_bnd_*` beats `A_rebuilt` (because of the boundary loss) but does **not** beat `D_bnd_*_frozen` — and train-vs-val curves show `train` Black teen TPR climbing while `val` plateaus → proves the ~100 Black teens per fold in UTKFace is the bottleneck for visual representation editing (even in blocks `13–19` with the right loss), pointing to targeted boundary data + system-level abstention as the next lever.
- **Ablation check (`M_plain_L1`):** If `M_plain_L1` stays near `A_rebuilt` while `M_bnd_*` improves, that confirms moving to blocks `13–19` alone is not enough without the age-18 boundary loss.

## Ethics and data

Raw UTKFace images stay exclusively in temporary server scratch (`--work`, deleted after the run); no per-image predictions or face images are ever committed. Aggregate results are saved to `results/followups/midblock_lora.json`.
