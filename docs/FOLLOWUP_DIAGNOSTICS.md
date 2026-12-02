# Diagnostics after the independent review (plan, 2026-11-26, written before any run)

Three cheap analyses on predictions and embeddings that already exist, prompted by the
independent review (CLAUDE.md Session Log 2026-11-26). They add no new training condition and
are outside the Holm family. Script: `scripts/followup_diagnostics.py` (Colab, Drive mounted).
Output: `results/followups/diagnostics.json` (aggregate only).

Models covered here: A, B, C, C2, E_inv, LEACE (band) - their out-of-fold (OOF) predictions are on
Drive (sha256 checked against each model's JSON). F1-1, F1-4 and F2 OOF files are only on the GPU
server; the same code runs on them in the server run.

## 1. Age-matched teen metrics (is the gap an age-mix artefact?)

- **Why:** the primary gap is stratified only into 0-9 and 10-17. If Black and White teens differ in
  their age mix inside 10-17, part of the gap and of the +1.9-yr over-estimation could be age mix plus
  regression to the mean. Follow-up 3 found the final-embedding over-estimation falls from +1.52 to
  +0.73 [-0.10, 1.56] when matched per year.
- **What:** per true year 10..17, each group's TPR and mean signed error; standardised to the pooled
  White + Black year mix; W - B difference with a 95% bootstrap CI (2,000 resamples within group x
  year, seed 0). Also the raw (unmatched) 10-17 values for comparison.
- **Reading:** report the share of the raw B - W error gap and teen TPR gap that remains after
  matching. Remaining share >= 0.75 with CI excluding 0 = "not an age-mix artefact"; <= 0.25 =
  "mostly age mix"; otherwise "partly".

## 2. ROC / threshold (ranking failure or a shift?)

- **What:** per group, AUC of "younger predicted age = child" for minors (0-17) vs adults (20-59), and
  for the boundary 15-17 vs 18-21; W - B AUC difference with bootstrap CI. Then: (a) the
  Black-only threshold that gives Black teens the White teen TPR at 18, its offset in years, and
  Black adult FPR (20-59) and 18-19 FPR at that threshold; (b) one global threshold that lifts Black
  teen TPR to White's, and every group's adult FPR at it.
- **Reading:** boundary AUC difference CI including 0 AND a Black-only offset that keeps Black adult
  FPR <= 0.05 = "a shift (calibration offset)"; boundary AUC clearly lower for Black (CI > 0) =
  "a ranking failure" (the embedding separates Black 15-17 from 18-21 less well). Group thresholds
  need race at filtering time (limit; not proposed as a fix).

## 3. Label check against a second source (FairFace)

- **Why:** every result so far is scored against UTKFace's labels, so "CLIP over-ages Black teens"
  and "UTKFace's labels under-age Black teens" give the same numbers.
- **What:** models A and E as evaluated (each fold's refit, rebuilt with its chosen setting, epochs
  and seed on its 4 training folds; the 5 fold models' predictions averaged), applied to all 86,744
  FairFace train faces (never used to train A or E). Check: the rebuilt fold models reproduce the
  committed OOF predictions on UTKFace. Per FairFace label bin (3-9, 10-19, 20-29, 30-39) and group
  (White, Black, East Asian, Indian): mean predicted age and share predicted < 18; Black - White
  difference with bootstrap CI.
- **Reading:** in the 10-19 bin, Black predicted older than White (CI > 0) and less often under 18
  = over-ageing also appears under FairFace's independent annotator labels -> "CLIP over-ages Black
  teens" gains support. No difference or the reverse -> UTKFace label error becomes a serious
  candidate. Limits stated: FairFace ages are annotator guesses in 10-year bins, and the age mix
  inside a bin may differ by group. The 20-29 bin shows whether A reproduces the audit's adult
  pattern (other models flagged Black adults more often).

## Predictions (before the run)

Isaac has not stated predictions for these diagnostics. Claude's: (1) partly (remaining share
0.25-0.75 for the error gap, higher for TPR); (2) mostly a shift: boundary AUCs close, offset ~2 yr;
(3) Black predicted older in the 10-19 bin by ~1-2 yr.

## Also in this step

- `results/comparisons_final.json` (`scripts/holm_final.py`): Holm over the final family (E_inv,
  F1_1, F1_4, F2) from the committed JSONs, recording that E is paired with the committed A and F
  with A rebuilt on the server (gap 0.105); a single-baseline version follows in the server run.
- `results/followups/fairface_data.json` copied from Drive into the repo.

## Result (2026-11-26, Colab T4, 263 s; added after the run, plan text above unchanged)

`results/followups/diagnostics.json` (git 9d36119 + this script, dirty = script copied in).
Checks: all six OOF files match the sha256 in their JSONs; A and E fold models rebuilt exactly
(max difference to the committed OOF predictions 0.000 yr); raw teen TPR gap of A = 0.333 =
A.json. Teens: White 750, Black 126.

**1. Age-matched (per true year 10-17).**

| Model | B-W error, raw -> matched [CI] | share left | Teen TPR gap, raw -> matched [CI] | share left |
|---|---|---|---|---|
| A | +3.20 -> +2.57 [1.64, 3.45] | 0.80 | 0.333 -> 0.210 [0.131, 0.285] | 0.63 |
| B | +3.10 -> +2.27 [1.31, 3.22] | 0.73 | 0.272 -> 0.156 [0.077, 0.234] | 0.57 |
| C | +2.45 -> +1.83 [0.97, 2.72] | 0.75 | 0.270 -> 0.159 [0.083, 0.239] | 0.59 |
| C2 | +2.47 -> +1.63 [0.68, 2.57] | 0.66 | 0.254 -> 0.123 [0.049, 0.196] | 0.49 |
| E_inv | +2.82 -> +2.27 [1.35, 3.19] | 0.81 | 0.300 -> 0.179 [0.102, 0.255] | 0.60 |
| LEACE band | +3.57 -> +2.77 [1.77, 3.72] | 0.78 | 0.278 -> 0.155 [0.080, 0.231] | 0.56 |

Reading: the over-estimation is **not an age-mix artefact** for A, C, E, LEACE (share >= 0.75, CI > 0)
and mostly survives for B, C2 ("partly"); the teen TPR gap is **partly** age mix (about 40% of it:
Black teens in UTKFace are older within 10-17), leaving ~12-21 points.

**2. ROC / threshold.** Minor-vs-adult AUC is high for both groups (White 0.99, Black 0.96-0.97).
At the boundary (15-17 vs 18-21) Black AUC is lower in every model (A: White 0.805, Black 0.719;
W-B +0.086 [0.010, 0.163]; E +0.083 [0.013, 0.161]; LEACE +0.090 [0.009, 0.174]; B, C, C2 CIs
include 0). A Black-only threshold that gives Black teens the White teen TPR must rise by
+4.5 to +6.2 yr, flagging 7.5-11.3% of Black adults (20-59) and 48-70% of Black 18-19-year-olds;
one global threshold at that level flags 5-17% of adults in every group. Reading: **a ranking
failure at the boundary (A, E, LEACE), not a simple shift**; no threshold fixes it within the
adult-FPR limit of 0.05.

**3. FairFace label check (A and E as evaluated, 86,744 FairFace faces).**

| FairFace label | A: Black - White mean predicted age | A: Black - White share < 18 | E: mean diff |
|---|---|---|---|
| 3-9 (B 2,072 / W 1,237) | +1.84 [1.59, 2.08] | -0.022 | +1.05 |
| **10-19 (B 1,518 / W 1,148)** | **-1.06 [-1.52, -0.60]** | **+0.135 [0.097, 0.174]** | **-1.35** |
| 20-29 | +0.89 [0.65, 1.14] | +0.018 | +0.77 |
| 30-39 | +1.78 [1.44, 2.12] | +0.003 | +1.49 |

Reading (rule above): in the 10-19 bin Black faces are predicted **younger** and flagged as under 18
**more** often (A: 56.1% vs 42.6%) -> the teen over-ageing seen against UTKFace's labels does **not**
appear under FairFace's labels; **UTKFace label error becomes a serious candidate**. Outside the teen
bin both models predict Black faces 0.8-1.8 yr older. Limits: FairFace ages are annotator guesses in
10-year bins; if annotators put older-looking Black teens into 20-29 (annotator adultification), the
Black 10-19 bin would hold younger faces and show this reversal. The two label sources disagree
exactly at the ages that matter; neither is verified.

**Post-hoc note (added after seeing the result, at Isaac's challenge; the reading above is the
pre-set one):** the 10-19 bin cannot carry that reading. (a) It contains 18- and 19-year-olds, so
'flagged under 18' mixes correct child flags with false alarms on adults and is not a detection rate;
(b) the mean predicted age depends on the unknown age mix inside a 10-year bin, which can easily
differ by 1 year between groups. The teen comparison is therefore **uninformative**, not
contradictory. In the bins without the 18 problem (3-9, 20-29, 30-39) both models predict Black faces
0.8-1.8 yr older, the same direction as on UTKFace (weak support, same bin-mix caveat). Net status:
over-ageing of Black teens is measured on UTKFace's exact labels and survives age matching, but has
not been verified with a second exact-age source; nothing available contradicts it.

**What changes:** the comparison of fixes (all scored on the same UTKFace labels) is unaffected.
The claim "CLIP over-ages Black teenagers" is stated as "measured against UTKFace's labels, not yet
verified with a second exact-age source". Report the teen gap raw and age-matched. Label validity (a dataset with
documented ages) is the main open question.

Claude's predictions: (1) "partly" - right for TPR, too pessimistic for the error gap; (2) "mostly a
shift" - wrong (ranking failure, offset 4.5-6 yr); (3) "Black older by 1-2 yr in 10-19" - wrong
(reversed).
