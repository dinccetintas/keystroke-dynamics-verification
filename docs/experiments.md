# Experiment log

Every configuration run on development cross-validation (decision 001: 10 folds, each a
17-subject validation half scored under the brief's protocol). Entries are appended by the run
scripts and never deleted; a rerun at a new commit adds a new entry.

Numbers are means over the 10 folds with the standard deviation across folds in brackets.
"Pooled" uses one global threshold per fold, as the brief's primary view. Evaluation subjects are
never used here.

## baseline — scaled Manhattan, raw 31 features (2026-12-02, commit `21047e5`)

- Command: `make dev-baseline`. Seed of the halves: see `configs/dev_cv_splits.json`.
- Deviation floor (decision 003) used 0 times (all folds, templates, features).

| enroll_k | view | AUC | FPR@TPR95 | FNR@TNR99 | EER |
| --- | --- | --- | --- | --- | --- |
| 10 | pooled (one global threshold) | 0.7924 (0.0201) | 0.6106 (0.0594) | 0.9653 (0.0190) | 0.2831 (0.0173) |
| 10 | per-subject mean | 0.8040 (0.0187) | 0.4393 (0.0414) | 0.7139 (0.0430) | 0.2324 (0.0161) |
| 10 | per-subject worst | 0.3535 (0.0939) | 0.9461 (0.0292) | 1.0000 (0.0000) | 0.6052 (0.0823) |
| 200 | pooled (one global threshold) | 0.9150 (0.0125) | 0.3950 (0.0723) | 0.7105 (0.0542) | 0.1564 (0.0118) |
| 200 | per-subject mean | 0.9106 (0.0123) | 0.3487 (0.0481) | 0.4823 (0.0417) | 0.1415 (0.0129) |
| 200 | per-subject worst | 0.7571 (0.0375) | 0.8014 (0.0965) | 0.9650 (0.0309) | 0.3182 (0.0309) |

Mean width of the per-fold 95% subject-bootstrap interval (pooled, 1000 replicates):

| enroll_k | AUC | FPR@TPR95 | FNR@TNR99 | EER |
| --- | --- | --- | --- | --- |
| 10 | 0.1697 | 0.2991 | 0.1428 | 0.1642 |
| 200 | 0.0757 | 0.2916 | 0.3291 | 0.0952 |

## A/A — baseline against itself, resampled templates (2026-12-02, commit `1530aa3`)

- Command: `uv run python scripts/aa_test.py`. 5 arm pairs x 10 folds, paired
  subject-block bootstrap (1000 replicates). True difference is zero by construction.

| enroll_k | metric | coverage of 0 | sd per-fold diff | mean CI width | max abs 10-fold mean diff | sd 10-fold mean diff |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | auc | 0.96 | 0.0184 | 0.0778 | 0.0079 | 0.0063 |
| 10 | fpr@tpr0.95 | 0.94 | 0.0752 | 0.2272 | 0.0618 | 0.0417 |
| 10 | fnr@tnr0.99 | 0.96 | 0.0338 | 0.1428 | 0.0136 | 0.0088 |
| 10 | eer | 0.98 | 0.0240 | 0.0957 | 0.0058 | 0.0038 |
| 200 | auc | 0.90 | 0.0031 | 0.0114 | 0.0015 | 0.0011 |
| 200 | fpr@tpr0.95 | 1.00 | 0.0147 | 0.0626 | 0.0051 | 0.0040 |
| 200 | fnr@tnr0.99 | 0.94 | 0.0264 | 0.0989 | 0.0123 | 0.0076 |
| 200 | eer | 0.96 | 0.0043 | 0.0153 | 0.0021 | 0.0012 |

## ablation-enter — baseline with all 31 features vs without H.Return, DD.l.Return, UD.l.Return (2026-12-03, commit `4b326d6`)

- Command: `uv run python scripts/feature_ablation.py --name enter --drop H.Return DD.l.Return UD.l.Return`. Decision 002 rule; candidate = 31 features.
- Pooled AUC, mean over k, all-features minus reduced: **+0.0031**, positive in 7 of 10 folds. Verdict: **inconclusive**.
- Per k: k = 10: +0.0002 (mean per-fold paired 95% CI [-0.0158, +0.0142]); k = 200: +0.0060 (mean per-fold paired 95% CI [+0.0010, +0.0116]).
- Guardrails (worsening, all-features minus reduced): eer -0.0007; fnr@tnr0.99 -0.0161.

## transform — encoder inputs without learning: clip vs clip + signed log (2026-12-03, commit `07a9614`)

- Command: `uv run python scripts/transform_ablation.py`. 19 inputs (10 holds, 9 flights, no Enter), standardised on the training half, primary scorer (decision 008).

| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |
| --- | --- | --- | --- | --- |
| baseline | 10 | 0.7924 (0.0201) | 0.2831 (0.0173) | 0.9653 (0.0190) |
| baseline | 200 | 0.9150 (0.0125) | 0.1564 (0.0118) | 0.7105 (0.0542) |
| clip | 10 | 0.8004 (0.0275) | 0.2869 (0.0241) | 0.8311 (0.0365) |
| clip | 200 | 0.9262 (0.0127) | 0.1549 (0.0180) | 0.6605 (0.0980) |
| clip+log | 10 | 0.7857 (0.0284) | 0.3008 (0.0275) | 0.8191 (0.0264) |
| clip+log | 200 | 0.9373 (0.0148) | 0.1388 (0.0177) | 0.6596 (0.1523) |

- clip+log minus clip (the decision): **-0.0018** pooled AUC (mean over k), positive in 4 of 10 folds, **inconclusive** (k = 10: -0.0148, k = 200: +0.0111; guardrail worsening: eer -0.0011, fnr@tnr0.99 -0.0065).
- clip minus baseline: **+0.0096** pooled AUC (mean over k), positive in 8 of 10 folds, **real** (k = 10: +0.0081, k = 200: +0.0111; guardrail worsening: eer +0.0011, fnr@tnr0.99 -0.0921).
- clip+log minus baseline: **+0.0078** pooled AUC (mean over k), positive in 6 of 10 folds, **inconclusive** (k = 10: -0.0067, k = 200: +0.0223; guardrail worsening: eer +0.0000, fnr@tnr0.99 -0.0985).

## A/A — baseline against itself, resampled templates (2026-12-04, commit `00863fe`)

- Command: `uv run python scripts/aa_test.py --pairs 200 --no-bootstrap`. 200 arm pairs x 10 folds,
  no intervals (point differences only). True difference is zero by construction.
- Decision 002's number: pooled metric, mean over k within a fold, 10-fold mean per pair;
  fold signs read in both directions of each pair.

| metric | sd of 10-fold mean diff | max abs | 3 x sd, rounded up | most folds same sign | share reaching 8/10 |
| --- | --- | --- | --- | --- | --- |
| auc | 0.0034 | 0.0098 | 0.011 | 9 / 10 | 0.058 |
| fpr@tpr0.95 | 0.0134 | 0.0396 | 0.041 | 10 / 10 | 0.072 |
| fnr@tnr0.99 | 0.0069 | 0.0190 | 0.021 | 9 / 10 | 0.052 |
| eer | 0.0036 | 0.0095 | 0.011 | 9 / 10 | 0.025 |

- Pairs 0-4 reproduce the 5-pair entry above exactly.
- Consequence (decision 002, amendment 1): the threshold becomes 0.011, and the "transform" entry's
  clip minus baseline (+0.0096, 8 / 10), logged there as real, is **inconclusive** under it.

## control-by-type — the encoder's input scaled by type, no learning (2026-12-04, commit `71bfb70`)

- Command: `uv run python scripts/control_by_type.py`. 19 inputs (no Enter), clipped; primary scorer. Decision 008, item 4 amendment.

| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |
| --- | --- | --- | --- | --- |
| baseline | 10 | 0.7924 (0.0201) | 0.2831 (0.0173) | 0.9653 (0.0190) |
| baseline | 200 | 0.9150 (0.0125) | 0.1564 (0.0118) | 0.7105 (0.0542) |
| control (per position) | 10 | 0.8004 (0.0275) | 0.2869 (0.0241) | 0.8311 (0.0365) |
| control (per position) | 200 | 0.9262 (0.0127) | 0.1549 (0.0180) | 0.6605 (0.0980) |
| control (by type) | 10 | 0.7817 (0.0334) | 0.3019 (0.0272) | 0.8489 (0.0410) |
| control (by type) | 200 | 0.9291 (0.0116) | 0.1464 (0.0131) | 0.6723 (0.0972) |

- MAP@R, control (per position): 0.4434 (0.0349).
- MAP@R, control (by type): 0.4446 (0.0337).
- by type minus per position: **-0.0079** pooled AUC (mean over k), positive in 3 of 10 folds, **inconclusive** (k = 10: -0.0187, k = 200: +0.0029; guardrail worsening: eer +0.0033, fnr@tnr0.99 +0.0147).
- by type minus baseline: **+0.0017** pooled AUC (mean over k), positive in 6 of 10 folds, **inconclusive** (k = 10: -0.0107, k = 200: +0.0141; guardrail worsening: eer +0.0044, fnr@tnr0.99 -0.0773).

## linear — E1 (WCCN) and E1b (LDA, all C − 1 directions) on the 19 encoder inputs (2026-12-04, commit `4fcb7c7`)

- Command: `uv run python scripts/linear_embedding.py`. Decision 008, item 9. Fitted per fold on the training half (per-position standardisation, then WCCN or LDA with subject labels); deterministic. LDA kept [16] directions of 19.

| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |
| --- | --- | --- | --- | --- |
| baseline | 10 | 0.7924 (0.0201) | 0.2831 (0.0173) | 0.9653 (0.0190) |
| baseline | 200 | 0.9150 (0.0125) | 0.1564 (0.0118) | 0.7105 (0.0542) |
| control (per position) | 10 | 0.8004 (0.0275) | 0.2869 (0.0241) | 0.8311 (0.0365) |
| control (per position) | 200 | 0.9262 (0.0127) | 0.1549 (0.0180) | 0.6605 (0.0980) |
| E1 WCCN | 10 | 0.8607 (0.0196) | 0.2352 (0.0239) | 0.7487 (0.0525) |
| E1 WCCN | 200 | 0.9436 (0.0101) | 0.1301 (0.0143) | 0.5923 (0.0819) |
| E1b LDA | 10 | 0.8568 (0.0200) | 0.2398 (0.0246) | 0.7502 (0.0533) |
| E1b LDA | 200 | 0.9403 (0.0106) | 0.1351 (0.0150) | 0.5996 (0.0811) |

Diagnostic panel (pooled AUC, mean over k and folds; never used to select):

| arm | mean_euclidean | centroid_cosine | scaled_manhattan | MAP@R |
| --- | --- | --- | --- | --- |
| control (per position) | 0.8633 | 0.8691 | 0.8597 | 0.4434 |
| E1 WCCN | 0.9022 | 0.9102 | 0.8468 | 0.4547 |
| E1b LDA | 0.8986 | 0.9070 | 0.8116 | 0.4506 |

- E1 WCCN minus control (per position): **+0.0389** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (k = 10: +0.0602, k = 200: +0.0175; guardrail worsening: eer -0.0383, fnr@tnr0.99 -0.0753).
  - Per k: k = 10: +0.0602, 10/10 folds positive, beats: yes; k = 200: +0.0175, 10/10 folds positive, beats: yes.
- E1 WCCN minus baseline: **+0.0485** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (k = 10: +0.0683, k = 200: +0.0286; guardrail worsening: eer -0.0371, fnr@tnr0.99 -0.1674).
  - Per k: k = 10: +0.0683, 10/10 folds positive, beats: yes; k = 200: +0.0286, 10/10 folds positive, beats: yes.
- E1b LDA minus E1 WCCN: **-0.0036** pooled AUC (mean over k), positive in 1 of 10 folds, **inconclusive** (k = 10: -0.0039, k = 200: -0.0033; guardrail worsening: eer +0.0048, fnr@tnr0.99 +0.0044).
  - Per k: k = 10: -0.0039, 2/10 folds positive, beats: no; k = 200: -0.0033, 0/10 folds positive, beats: no.
- E1b LDA minus baseline: **+0.0449** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (k = 10: +0.0644, k = 200: +0.0253; guardrail worsening: eer -0.0323, fnr@tnr0.99 -0.1630).
  - Per k: k = 10: +0.0644, 10/10 folds positive, beats: yes; k = 200: +0.0253, 9/10 folds positive, beats: yes.
- Check: the per-position control row recomputed through `score_fold` reproduces the "transform" entry
  exactly (0.8004 / 0.9262), so the new path scores as the old one did.
- Predictions (decision 008, item 9, written before the run):
  - **P13 failed in its second half.** E1 beats the baseline at k = 10 (+0.0683, 10/10) as predicted, but
    also at k = 200 (+0.0286, 10/10), where "not beat" was predicted.
  - **P13b held:** LDA − WCCN −0.0036, inconclusive, within ±0.005. Note the sign: 1 of 10 folds positive,
    0 of 10 at k = 200; the 3 dropped directions held more identity than noise for new people.
  - **P13c held:** the gain over the control row is larger at k = 10 (+0.0602) than at k = 200 (+0.0175).
- Consequence: E1 (WCCN, 0.9022) is the new bar for the whole system; by decision 002 the simpler model is kept
  on ties, so an encoder must now beat E1, not only the baseline. P14 (A0 does not beat E1) is now a
  prediction against 0.9022.
- Independent leakage audit (code only, 2026-12-04): no finding above minor; perturbing validation
  subjects leaves every fitted quantity bit-identical. "E1 − baseline" mixes inputs, scorer and
  transform; "E1 − control row" isolates learning.

## cost — GRU encoder (decision 010) training and embedding time (2026-12-04)

- Fold 0 training half (17 subjects, 6,800 windows), P = 12, 200 steps, 4 threads, no metric computed.
  Script kept outside the repository (engineering timing only).

| K | windows per batch | ms per step |
| --- | --- | --- |
| 2 | 24 | 17.9 |
| 4 | 48 | 14.8 |
| 11 | 132 | 26.3 |

- Embedding 6,800 windows: 0.3 s. Scoring one fold with the panel: about 3.5 s (from the "linear" run).
- Projections (K = 4): one run of 500 steps ≈ 11 s, of 2000 steps ≈ 34 s. Grid of decision 010
  (12 runs) ≈ 4 min. Decision 007's A0 (50 runs) ≈ 28 min at 2000 steps. D5b (150 runs, steps × 4/K)
  ≈ 110 min at 2000 steps, inside its 2-hour cap but close; ≈ 30 min at 500.

## linear-shuffled — post-hoc: WCCN with shuffled training labels (2026-12-04, commit `f201994`)

- Command: `uv run python scripts/linear_shuffled.py`. Decision 008, item 9, post-hoc control; labels permuted across the training attempts with `default_rng(0)` per fold. Primary scorer.

| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |
| --- | --- | --- | --- | --- |
| control (per position) | 10 | 0.8004 (0.0275) | 0.2869 (0.0241) | 0.8311 (0.0365) |
| control (per position) | 200 | 0.9262 (0.0127) | 0.1549 (0.0180) | 0.6605 (0.0980) |
| E1 WCCN | 10 | 0.8607 (0.0196) | 0.2352 (0.0239) | 0.7487 (0.0525) |
| E1 WCCN | 200 | 0.9436 (0.0101) | 0.1301 (0.0143) | 0.5923 (0.0819) |
| WCCN, shuffled labels | 10 | 0.8467 (0.0106) | 0.2404 (0.0130) | 0.7720 (0.0466) |
| WCCN, shuffled labels | 200 | 0.9481 (0.0076) | 0.1261 (0.0123) | 0.5293 (0.0680) |

- E1 WCCN minus shuffled: **+0.0048** pooled AUC (mean over k), positive in 6 of 10 folds, **inconclusive** (k = 10: +0.0140, k = 200: -0.0044; guardrail worsening: eer -0.0006, fnr@tnr0.99 +0.0199).
  - Per k: k = 10: +0.0140, 8/10 folds positive, beats: yes; k = 200: -0.0044, 2/10 folds positive, beats: no.
- shuffled minus control (per position): **+0.0341** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (k = 10: +0.0463, k = 200: +0.0219; guardrail worsening: eer -0.0376, fnr@tnr0.99 -0.0952).
  - Per k: k = 10: +0.0463, 10/10 folds positive, beats: yes; k = 200: +0.0219, 10/10 folds positive, beats: yes.
- Prediction (decision 008, item 9, post-hoc control, written before the run): **failed.** Predicted WCCN −
  shuffled real and shuffled − control row in [−0.02, +0.01]. Observed the reverse: shuffled − control
  +0.0341 (10/10, real); WCCN − shuffled +0.0048 (6/10, inconclusive).
- Reading: about 88% of E1's gain over the control row (0.0341 of 0.0389) needs no identity labels. Whitening by
  the training half's total covariance (close to PCA whitening) does it. Identity labels add little: +0.014 at
  k = 10 (8/10), −0.004 at k = 200 (2/10). E1's verdict stands (this is post-hoc); its explanation changes.

## gru-grid — decision 010 grid on the inner split (2026-12-04, commit `ecb33b9`)

- Command: `uv run python scripts/gru_grid.py`. A0 (CMU only), GRU 2 × 64 bidirectional, pooling C, P = 12, K = 4, Adam, seeds [0, 1, 2]. Train: 12 inner subjects; score: 5 inner-validation subjects (`configs/inner_split.json`), primary scorer, pooled AUC.

| steps | lr | seed | AUC k=10 | AUC k=200 | AUC mean over k | MAP@R | loss first 50 → last 50 | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.001 | 0 | 0.8867 | 0.9462 | 0.9165 | 0.6142 | 1.904 → 1.020 | 9 |
| 500 | 0.001 | 1 | 0.8745 | 0.9613 | 0.9179 | 0.6525 | 1.831 → 1.021 | 8 |
| 500 | 0.001 | 2 | 0.8701 | 0.9228 | 0.8965 | 0.6402 | 1.887 → 0.935 | 9 |
| 500 | 0.0003 | 0 | 0.8847 | 0.9456 | 0.9152 | 0.6397 | 1.810 → 1.203 | 9 |
| 500 | 0.0003 | 1 | 0.8755 | 0.9591 | 0.9173 | 0.6682 | 1.805 → 1.228 | 8 |
| 500 | 0.0003 | 2 | 0.8950 | 0.9588 | 0.9269 | 0.6937 | 1.900 → 1.143 | 9 |
| 2000 | 0.001 | 0 | 0.8818 | 0.9335 | 0.9076 | 0.6693 | 1.904 → 0.446 | 32 |
| 2000 | 0.001 | 1 | 0.8802 | 0.9531 | 0.9167 | 0.6578 | 1.831 → 0.503 | 30 |
| 2000 | 0.001 | 2 | 0.8751 | 0.9580 | 0.9165 | 0.6272 | 1.887 → 0.382 | 33 |
| 2000 | 0.0003 | 0 | 0.9185 | 0.9637 | 0.9411 | 0.7005 | 1.810 → 0.711 | 31 |
| 2000 | 0.0003 | 1 | 0.8687 | 0.9324 | 0.9005 | 0.6690 | 1.805 → 0.790 | 33 |
| 2000 | 0.0003 | 2 | 0.8699 | 0.9391 | 0.9045 | 0.6331 | 1.900 → 0.678 | 32 |

| steps | lr | seed-mean AUC | seed sd |
| --- | --- | --- | --- |
| 500 | 0.001 | 0.9103 | 0.0120 |
| 500 | 0.0003 | 0.9198 | 0.0063 |
| 2000 | 0.001 | 0.9136 | 0.0052 |
| 2000 | 0.0003 | 0.9154 | 0.0224 |

- Best seed-mean: steps 500, lr 0.0003. **Chosen (decision 010 tie rule): steps 500, lr 0.0003.**
- Tie rule: the cheapest configuration, 500 / 0.001 (0.9103), trails the best by 0.0095, more than the
  best's seed sd (0.0063), so the best (500 / 0.0003) is kept. Total wall-clock about 4 min.
- **Not comparable with 10-fold numbers:** 5 validation subjects, each with 4 impostors; these AUCs say
  nothing about E1 (0.9022) or the baseline. They only rank the grid.
- Seed spread (sd 0.005-0.022) is as large as the gaps between configurations (≤ 0.010): the choice is noisy,
  as decision 010 expected.
- **P16 (decision 010), partly held.** Losses fell in all 12 runs. At lr 0.001, 2000 steps beat 500 by
  +0.0033 (less than the margin, as predicted). At lr 0.0003, 2000 steps scored −0.0044 *below* 500: "2000 beats
  500" failed there, though the gap is within the margin. Training loss keeps falling to 2000 steps (0.38-0.79)
  while inner-validation AUC does not rise: the 12 identities are fitted beyond what transfers.

## pilot — D6: A1 pre-training cost, sanity gate, step count (2026-12-05, commit `52a7ad9`)

- Command: `uv run python scripts/pilot.py`. Decisions 007 (pilot) and 011. Seed 0. Aalto train: {'users': 15462, 'removed_on_clock_grid': 538, 'windows': 742776}. No CMU metric computed.
- Gate sets: Aalto 500 users, CA-159 31 users (eligible trials). One gate evaluation ≈ 1.3 s.

| encoder | Aalto gate AUC | CA-159 gate AUC (transfer) | loss (mean of last 500 steps) |
| --- | --- | --- | --- |
| random weights | 0.7733 | 0.7768 | — |
| A1, 5,000 steps | 0.9446 | 0.9067 | 2.022 |
| A1, 10,000 steps | 0.9519 | 0.9221 | 1.914 |
| A1, 20,000 steps | 0.9572 | 0.9189 | 1.833 |
| A1, 50,000 steps | 0.9618 | 0.9231 | 1.744 |

- Pre-training: 23.5 ms per step (19.6 min for 50,000 steps, gate time excluded).
- **Decision 011 rule → pre-training steps: 5,000.** Gate margin over random weights at that point: Aalto +0.1712, CA-159 +0.1299 (pass needs ≥ 0.05).
- Fine-tuning time on the tuning fold (500 steps): A0 7.6 s, A1 6.8 s.
- Scaler shift if the tuning fold's CMU training windows were added to Aalto's: hold_mean 0.14%, hold_std 0.01%, flight_mean 0.38%, flight_std 0.01%.
- Predictions (decision 011, written before the pilot):
  - **P12, Aalto half: held.** Margin over random weights +0.171 at the chosen 5,000 steps (> 0.10).
  - **P17: held.** 23.5 ms per step, 19.6 min for 50,000 (predicted 15-25 ms, 13-21 min). The 200-step smoke
    test's 33.9 ms included start-up cost.
  - **P18: half held.** Random weights 0.773 (in 0.70-0.85); the rule stopped at **5,000**, not 20,000.
  - **P19: held.** CA-159 transfer margin +0.130 at 5,000 steps.
- The gate keeps rising slowly (+0.017 from 5,000 to 50,000 on Aalto); the rule stops at the first step that adds
  less than 0.01, as written. Every external arm pre-trains for 5,000 steps (≈ 2 min per seed), far below the
  budget ceiling.
- The scaler shift (< 0.4%) confirms decision 011, choice 2. The pilot's weights are not reused in decision 007.

## d5b — decision 009: K ∈ {2, 4, 11} for A0 (2026-12-05, commit `a29ee7b`)

- Command: `uv run python scripts/k_experiment.py`. P = 12, lr 0.0003, steps 500 × 4 / K (K=2: 1000, K=4: 500, K=11: 182), seeds [0, 1, 2, 3, 4], 10 folds. Wall-clock 38 min.

| K | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | MAP@R | final loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.7924 | 0.9249 | 0.8587 (0.0063) | 0.2213 | 0.7859 | 0.3561 | 1.372 |
| 4 | 0.7806 | 0.9180 | 0.8493 (0.0038) | 0.2297 | 0.8062 | 0.3306 | 1.193 |
| 11 | 0.7543 | 0.9032 | 0.8287 (0.0099) | 0.2523 | 0.8340 | 0.2876 | 1.311 |

- sd_seed (largest of the three arms): 0.0099.

- K = 2 minus K = 4: **+0.0094** (threshold 0.0297), folds positive 8/10, seed pairings positive 4/5, **inconclusive** (k = 10: +0.0119, k = 200: +0.0069; guardrail worsening: eer -0.0084, fnr@tnr0.99 -0.0202).
- K = 11 minus K = 4: **-0.0206** (threshold 0.0297), folds positive 1/10, seed pairings positive 0/5, **inconclusive** (k = 10: -0.0263, k = 200: -0.0148; guardrail worsening: eer +0.0226, fnr@tnr0.99 +0.0279).
- **P15 (decision 009) held:** no K is really better than K = 4; point estimates ordered K = 2 > 4 > 11, as
  Chung et al.'s table led us to expect, all within the threshold. **K = 4 is kept.**
- The threshold is 0.0297, not 0.011: the GRU's seed spread (sd up to 0.0099 at K = 11, 0.0038 at K = 4) is
  much larger than the deterministic A/A spread. Decision 007's A3 − A0 will face `max(0.011, 3 × sd_seed)`
  measured on its own seeds; at these spreads a gain must exceed roughly 0.012-0.03.
- Descriptive only (these runs are never reused, decision 009): A0 at K = 4 reaches 0.8493, below the baseline
  (0.8537), the by-type no-learning row (0.8554) and E1 (0.9022). P14 is not called here; decision 007's A0
  with fresh seeds decides it.

## d7 — decision 007's runs, as decision 012 carries them out (2026-12-05, commit `af7e109-dirty`)

- Command: `uv run python scripts/d7_runs.py`. Development folds only.
- A3 pre-training: Aalto {'users': 15462, 'removed_on_clock_grid': 538, 'windows': 742776}; CA-159 {'users': 124, 'removed_on_clock_grid': 0, 'windows': 22798}. CA-159 batch share 2.98%. 5,000 steps, lr 0.001. Scaler (Aalto + CA-159 train windows): TimingScaler(hold_mean=0.10915227387311287, hold_std=0.03675766060324622, flight_mean=0.11187739759742929, flight_std=0.22419820127437556).

| A3 seed | Aalto gate random → trained | CA-159 gate random → trained | pass | loss (last 500) | min |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.7729 → 0.9452 | 0.7765 → 0.9110 | yes | 2.040 | 1.9 |
| 1 | 0.7721 → 0.9431 | 0.7487 → 0.9061 | yes | 2.036 | 1.8 |
| 2 | 0.7820 → 0.9436 | 0.7745 → 0.9143 | yes | 2.049 | 1.8 |
| 100 | 0.7889 → 0.9350 | 0.7821 → 0.9065 | yes | 2.023 | 1.9 |
| 101 | 0.7657 → 0.9432 | 0.7592 → 0.9054 | yes | 2.056 | 2.0 |
| 102 | 0.7759 → 0.9401 | 0.7838 → 0.9123 | yes | 2.046 | 2.0 |

A3 grid on the inner split (fine-tuned from pre-training seeds [0, 1, 2]; pooled AUC mean over k on the 5 inner-validation subjects; not comparable with 10-fold numbers):

| steps | lr | per seed | seed mean | seed sd |
| --- | --- | --- | --- | --- |
| 500 | 0.001 | 0.9339, 0.9243, 0.8595 | 0.9059 | 0.0405 |
| 500 | 0.0003 | 0.9145, 0.9225, 0.8970 | 0.9113 | 0.0130 |
| 2000 | 0.001 | 0.9334, 0.9089, 0.9126 | 0.9183 | 0.0132 |
| 2000 | 0.0003 | 0.9216, 0.9175, 0.9347 | 0.9246 | 0.0090 |

- **A3's configuration (decision 010 rule): steps 2000, lr 0.001.** A0's: steps 500, lr 0.0003 (decision 010).

Final runs, 10 dev folds, primary scorer, pooled (seed mean; seed sd of the mean over k):

| arm | seeds | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | MAP@R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | [100, 101, 102, 103, 104] | 0.7745 | 0.9154 | 0.8450 (0.0077) | 0.2358 | 0.8107 | 0.3226 |
| A3 | [100, 101, 102] | 0.8428 | 0.9425 | 0.8927 (0.0041) | 0.1904 | 0.6748 | 0.4250 |
| A3 zero-shot | [100, 101, 102] | 0.7712 | 0.9127 | 0.8420 (0.0051) | 0.2407 | 0.7780 | 0.3743 |
| baseline | — | 0.7924 | 0.9150 | 0.8537 | 0.2197 | 0.8379 | — |
| by-type row | — | 0.7817 | 0.9291 | 0.8554 | 0.2241 | 0.7606 | — |
| E1 (WCCN) | — | 0.8607 | 0.9436 | 0.9022 | 0.1826 | 0.6705 | — |

- sd_seed: A0 0.0077 (5 seeds), A3 0.0041 (3 seeds), zero-shot 0.0051; decision sd_seed = 0.0077.
- **Decision (decision 007, read by decision 012):**
- A3 minus A0: **+0.0477** (threshold 0.0230), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0683, k = 200: +0.0271; guardrail worsening: eer -0.0453, fnr@tnr0.99 -0.1359).
- Descriptive: zero-shot A3 and the references (a deterministic reference is paired with every seed of the candidate; sd_seed is the candidate's own):
- A3 zero-shot minus A0: **-0.0030** (threshold 0.0230), folds positive 4/10, seed pairings positive 2/3, **inconclusive** (k = 10: -0.0033, k = 200: -0.0028; guardrail worsening: eer +0.0050, fnr@tnr0.99 -0.0327).
- A0 minus baseline: **-0.0088** (threshold 0.0230), folds positive 3/10, seed pairings positive 1/5, **inconclusive** (k = 10: -0.0179, k = 200: +0.0004; guardrail worsening: eer +0.0160, fnr@tnr0.99 -0.0272).
- A0 minus by-type row: **-0.0105** (threshold 0.0230), folds positive 4/10, seed pairings positive 1/5, **inconclusive** (k = 10: -0.0072, k = 200: -0.0137; guardrail worsening: eer +0.0116, fnr@tnr0.99 +0.0502).
- A0 minus E1 (WCCN): **-0.0572** (threshold 0.0230), folds positive 0/10, seed pairings positive 0/5, **inconclusive** (k = 10: -0.0862, k = 200: -0.0282; guardrail worsening: eer +0.0531, fnr@tnr0.99 +0.1402).
- A3 minus baseline: **+0.0390** (threshold 0.0123), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0504, k = 200: +0.0275; guardrail worsening: eer -0.0293, fnr@tnr0.99 -0.1631).
- A3 minus by-type row: **+0.0373** (threshold 0.0123), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0611, k = 200: +0.0134; guardrail worsening: eer -0.0337, fnr@tnr0.99 -0.0858).
- A3 minus E1 (WCCN): **-0.0095** (threshold 0.0123), folds positive 3/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.0179, k = 200: -0.0011; guardrail worsening: eer +0.0078, fnr@tnr0.99 +0.0043).
- Fine-tuning and scoring wall-clock (final runs): 36 min.
- Notes (added 2026-12-06, before the interval run): the commit tag reads `af7e109-dirty` only because a working note
  had uncommitted text when the run ended; the code was `af7e109`. The zero-shot-minus-A0 line used the decision
  sd_seed (0.0077), not "the candidate's own" as the text says; the script's text is corrected. A3 − A0 is
  +0.0247 above its threshold, far outside decision 002's ±0.002 band, so no A/A rerun is needed (the script now
  prints this check). An independent code-only audit (subagent, results unseen) found nothing blocking: no
  evaluation subject loaded, no validation-fold statistic, decision 012 followed. Its should-fix items: the
  paired intervals decision 007 asks for were missing (entry "d7-intervals" adds them); `compare_seeded` did not
  check that every run covers the same folds (now checked and tested).
- Prediction checks (D7; written 2026-12-06 from the table above):
  - **P9 held, all three parts:** zero-shot A3 does not beat A0 (−0.0030, inconclusive); fine-tuned A3 does
    (+0.0477 > 0.0230, 10/10 folds, 3/3 seed pairings); mostly at k = 10 (+0.0683 against +0.0271 at k = 200).
  - **P12 held:** every A3 pre-training passes both gates (Aalto margins +0.154 to +0.172, above 0.10; CA-159
    +0.128 to +0.158).
  - **P14 held:** A0 does not beat E1 (−0.0572); A0 does not beat the baseline either (−0.0088, inconclusive).
  - **P20 held:** threshold 0.0230 (sd_seed 0.0077, A0's), inside 0.012-0.030.
  - **P21 held:** A3 does not beat E1 (−0.0095, 3/10 folds, 0/3 seed pairings, inconclusive).
- Reading: external pre-training is what lifts the GRU from below the baseline (A0 0.8450) to near E1 (A3
  0.8927). A3 also beats the baseline (+0.0390) and the by-type row (+0.0373), both real. A3 and E1 cannot be
  told apart; on a tie decision 007 keeps the simpler model. The arms' fine-tuning differs too (A3: 2,000 steps,
  lr 0.001; A0: 500, lr 0.0003), each chosen by its own grid as decision 007 requires: A0's grid tried 2,000
  steps and lr 0.001 and did not choose them, so the gain is not A0 being denied A3's recipe. What the gain
  comes from (identity or label-free pre-training) is the shuffled-label control's question (decision 013).

## d7-intervals — decision 007's paired subject-bootstrap intervals for D7 (2026-12-06, commit `f34a7ea`)

- Command: `uv run python scripts/d7_intervals.py`. A0's and A3's final runs re-run with their seeds: 58 runs re-run in this call, each reproducing the saved metrics exactly (otherwise the script stops); 22 min. Primary scorer, pooled. Paired subject-block bootstrap, 1000 replicates, 95% percentile intervals, one per fold and seed pairing (170 in all, 18 min).
- Decision recomputed from the saved runs (with the new fold-coverage check): A3 − A0 +0.0477, threshold 0.0230, **real** (unchanged).

| comparison | enroll_k | metric | mean difference | mean per-fold interval | intervals above 0 | intervals below 0 |
| --- | --- | --- | --- | --- | --- | --- |
| A3 − A0 | 10 | auc | +0.0727 | [+0.0153, +0.1341] | 18/30 | 0/30 |
| A3 − A0 | 10 | eer | -0.0617 | [-0.1207, -0.0029] | 0/30 | 15/30 |
| A3 − A0 | 10 | fnr@tnr0.99 | -0.1275 | [-0.2514, -0.0267] | 0/30 | 23/30 |
| A3 − A0 | 200 | auc | +0.0310 | [+0.0070, +0.0575] | 22/30 | 0/30 |
| A3 − A0 | 200 | eer | -0.0378 | [-0.0730, -0.0032] | 0/30 | 20/30 |
| A3 − A0 | 200 | fnr@tnr0.99 | -0.1514 | [-0.2970, -0.0212] | 0/30 | 19/30 |
| A3 − baseline | 10 | auc | +0.0504 | [-0.0127, +0.1129] | 12/30 | 0/30 |
| A3 − baseline | 10 | eer | -0.0360 | [-0.0998, +0.0302] | 0/30 | 5/30 |
| A3 − baseline | 10 | fnr@tnr0.99 | -0.1885 | [-0.3168, -0.0453] | 0/30 | 26/30 |
| A3 − baseline | 200 | auc | +0.0275 | [+0.0033, +0.0571] | 19/30 | 0/30 |
| A3 − baseline | 200 | eer | -0.0226 | [-0.0625, +0.0127] | 0/30 | 4/30 |
| A3 − baseline | 200 | fnr@tnr0.99 | -0.1377 | [-0.2894, +0.0498] | 0/30 | 9/30 |
| A0 − baseline | 10 | auc | -0.0179 | [-0.0863, +0.0451] | 0/50 | 4/50 |
| A0 − baseline | 10 | eer | +0.0215 | [-0.0412, +0.0903] | 6/50 | 0/50 |
| A0 − baseline | 10 | fnr@tnr0.99 | -0.0637 | [-0.1549, +0.0606] | 0/50 | 2/50 |
| A0 − baseline | 200 | auc | +0.0004 | [-0.0287, +0.0331] | 1/50 | 0/50 |
| A0 − baseline | 200 | eer | +0.0105 | [-0.0341, +0.0498] | 1/50 | 0/50 |
| A0 − baseline | 200 | fnr@tnr0.99 | +0.0094 | [-0.1277, +0.2069] | 1/50 | 0/50 |
| A3 zero-shot − baseline | 10 | auc | -0.0211 | [-0.0711, +0.0283] | 0/30 | 5/30 |
| A3 zero-shot − baseline | 10 | eer | +0.0299 | [-0.0222, +0.0850] | 7/30 | 0/30 |
| A3 zero-shot − baseline | 10 | fnr@tnr0.99 | -0.1115 | [-0.2291, +0.0320] | 0/30 | 4/30 |
| A3 zero-shot − baseline | 200 | auc | -0.0024 | [-0.0236, +0.0224] | 0/30 | 0/30 |
| A3 zero-shot − baseline | 200 | eer | +0.0120 | [-0.0215, +0.0429] | 2/30 | 0/30 |
| A3 zero-shot − baseline | 200 | fnr@tnr0.99 | -0.0083 | [-0.1465, +0.1753] | 0/30 | 0/30 |
| A3 zero-shot − A0 | 10 | auc | +0.0011 | [-0.0523, +0.0577] | 2/30 | 0/30 |
| A3 zero-shot − A0 | 10 | eer | +0.0043 | [-0.0541, +0.0613] | 0/30 | 1/30 |
| A3 zero-shot − A0 | 10 | fnr@tnr0.99 | -0.0505 | [-0.1391, +0.0331] | 0/30 | 4/30 |
| A3 zero-shot − A0 | 200 | auc | +0.0012 | [-0.0240, +0.0273] | 1/30 | 2/30 |
| A3 zero-shot − A0 | 200 | eer | -0.0031 | [-0.0374, +0.0320] | 2/30 | 1/30 |
| A3 zero-shot − A0 | 200 | fnr@tnr0.99 | -0.0220 | [-0.1457, +0.0895] | 0/30 | 2/30 |

## d7-shuffled — decision 007's shuffled-label control, as decision 013 fixes it (2026-12-06, commit `f34a7ea-dirty`)

- Command: `uv run python scripts/d7_shuffled.py`. A3's recipe with person labels permuted across Aalto sentences and CA-159 sessions; seeds 100-102 paired with A3's; fine-tuning 2000 steps, lr 0.001. Development folds only.

| seed | Aalto gate random → trained | CA-159 gate random → trained | margin ≥ 0.05 | loss (last 500) |
| --- | --- | --- | --- | --- |
| 100 | 0.7889 → 0.6296 | 0.7821 → 0.6496 | no | 3.474 |
| 101 | 0.7657 → 0.5361 | 0.7592 → 0.5270 | no | 3.474 |
| 102 | 0.7759 → 0.5546 | 0.7838 → 0.5688 | no | 3.473 |

| arm | seeds | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | MAP@R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shuffled | [100, 101, 102] | 0.8157 | 0.9304 | 0.8730 (0.0023) | 0.2093 | 0.7527 | 0.3825 |
| shuffled zero-shot | [100, 101, 102] | 0.5929 | 0.7582 | 0.6756 (0.0358) | 0.3752 | 0.9324 | 0.2034 |
| A0 | [100, 101, 102, 103, 104] | 0.7745 | 0.9154 | 0.8450 (0.0077) | 0.2358 | 0.8107 | 0.3226 |
| A3 | [100, 101, 102] | 0.8428 | 0.9425 | 0.8927 (0.0041) | 0.1904 | 0.6748 | 0.4250 |

- sd_seed: shuffled 0.0023, shuffled zero-shot 0.0358, A0 0.0077, A3 0.0041.
- shuffled − A0: **+0.0281** (threshold 0.0230), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0412, k = 200: +0.0150; guardrail worsening: eer -0.0265, fnr@tnr0.99 -0.0581).
- Distance from the threshold: +0.0050 (more than ±0.002; no A/A rerun needed).
- A3 − shuffled: **+0.0196** (threshold 0.0123), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0271, k = 200: +0.0121; guardrail worsening: eer -0.0189, fnr@tnr0.99 -0.0779).
- Distance from the threshold: +0.0073 (more than ±0.002; no A/A rerun needed).
- shuffled zero-shot − A0: **-0.1694** (threshold 0.1073), folds positive 0/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.1816, k = 200: -0.1572; guardrail worsening: eer +0.1395, fnr@tnr0.99 +0.1217).
- Distance from the threshold: -0.2767 (more than ±0.002; no A/A rerun needed).

| comparison | enroll_k | metric | mean difference | mean per-fold interval | intervals above 0 | intervals below 0 |
| --- | --- | --- | --- | --- | --- | --- |
| shuffled − A0 | 10 | auc | +0.0455 | [-0.0057, +0.0992] | 13/30 | 0/30 |
| shuffled − A0 | 10 | eer | -0.0378 | [-0.0906, +0.0146] | 0/30 | 10/30 |
| shuffled − A0 | 10 | fnr@tnr0.99 | -0.0622 | [-0.1606, +0.0127] | 0/30 | 10/30 |
| shuffled − A0 | 200 | auc | +0.0189 | [-0.0032, +0.0434] | 11/30 | 0/30 |
| shuffled − A0 | 200 | eer | -0.0239 | [-0.0558, +0.0076] | 0/30 | 10/30 |
| shuffled − A0 | 200 | fnr@tnr0.99 | -0.0610 | [-0.1990, +0.0487] | 0/30 | 6/30 |
| A3 − shuffled | 10 | auc | +0.0271 | [-0.0166, +0.0741] | 8/30 | 0/30 |
| A3 − shuffled | 10 | eer | -0.0239 | [-0.0717, +0.0217] | 0/30 | 5/30 |
| A3 − shuffled | 10 | fnr@tnr0.99 | -0.0653 | [-0.1551, +0.0141] | 0/30 | 12/30 |
| A3 − shuffled | 200 | auc | +0.0121 | [-0.0045, +0.0292] | 11/30 | 0/30 |
| A3 − shuffled | 200 | eer | -0.0139 | [-0.0395, +0.0119] | 0/30 | 6/30 |
| A3 − shuffled | 200 | fnr@tnr0.99 | -0.0904 | [-0.2017, +0.0232] | 0/30 | 13/30 |
| shuffled zero-shot − A0 | 10 | auc | -0.1773 | [-0.2534, -0.0935] | 0/30 | 28/30 |
| shuffled zero-shot − A0 | 10 | eer | +0.1252 | [+0.0489, +0.2021] | 24/30 | 0/30 |
| shuffled zero-shot − A0 | 10 | fnr@tnr0.99 | +0.0729 | [+0.0014, +0.1698] | 16/30 | 0/30 |
| shuffled zero-shot − A0 | 200 | auc | -0.1532 | [-0.2080, -0.0952] | 0/30 | 30/30 |
| shuffled zero-shot − A0 | 200 | eer | +0.1449 | [+0.0877, +0.2009] | 30/30 | 0/30 |
| shuffled zero-shot − A0 | 200 | fnr@tnr0.99 | +0.1634 | [+0.0556, +0.2931] | 26/30 | 0/30 |
- Notes (added 2026-12-06): the first call finished every run, then stopped at the summary (`saved_arm` gave A0
  and A3 rows without a `seed` column); after that one-line fix the second call read every run from disk and
  re-trained nothing. The commit tag reads `f34a7ea-dirty` for that fix. One k = 10 warning (AUC 0.493) came
  from a shuffled zero-shot fold; that arm is near chance by design.
- Prediction checks (decision 013; written 2026-12-06 from the tables above):
  - **P10 failed:** the shuffled control beats A0 (+0.0281 > 0.0230, 10/10 folds, 3/3 seed pairings, real;
    +0.0050 above the threshold). The per-fold intervals are weaker: 13/30 above 0 at k = 10, 11/30 at k = 200,
    none below.
  - **P22 held:** A3 − shuffled is real (+0.0196 > 0.0123, 10/10 folds, 3/3 seed pairings).
  - **P23 held, and more:** no shuffled pre-training passes the gate; each one ends *below* its random weights
    (Aalto −0.16 to −0.23, CA-159 −0.13 to −0.23). The loss stays near 3.47 for all three seeds.
- Reading: neither of decision 007's two outcomes. The order is A3 > shuffled > A0, and the A3 − A0 gain splits
  exactly into two real parts on the same seeds: +0.0281 that needs no identity (shuffled − A0, 59%) and +0.0196
  that does (A3 − shuffled, 41%). The label-free part is not transferable features: the shuffled encoder scores
  0.6756 before fine-tuning, far below A0. It is a better starting point and setting for CMU fine-tuning.
  Decision 007 lists the candidates: input statistics, initialisation, extra optimisation. Two of them are
  recipe differences that the shuffled arm shares with A3 and not with A0. One is the scaler (external windows
  against the fold's CMU windows). The other is the fine-tuning configuration (2,000 steps, lr 0.001 against
  500, lr 0.0003; A0's inner-split grid ranked them 0.9136 against 0.9198, inside its seed noise). The
  report must not say "A3 learned identity from external data" for the whole gain; only the +0.0196 share is
  identity. Like E1's label control (entry "linear-shuffled"), much of the gain needs no labels.

## d7-attribution — decision 007's A1, A2 and dose-response, as decision 014 fixes them (2026-12-06, commit `557eb36`)

- Command: `uv run python scripts/d7_attribution.py`. Development folds only. Dose users: one draw (seed 7) over the sorted Aalto train users; the 124 are inside the 1,000: True.
- Pre-training windows: A1 742,776 (15462 users), A2 22,798 (124 users), Aalto-124 6,016 (124 users), Aalto-1000 47,919 (1000 users). 5,000 steps each.

| arm | seed | Aalto gate random → trained | CA-159 gate random → trained | own source | own margin ≥ 0.05 | loss (last 500) | min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 0.7733 → 0.9431 | 0.7768 → 0.9156 | aalto | yes | 2.019 | 2.2 |
| A1 | 1 | 0.7727 → 0.9353 | 0.7490 → 0.9056 | aalto | yes | 2.000 | 2.2 |
| A1 | 2 | 0.7823 → 0.9404 | 0.7747 → 0.9155 | aalto | yes | 2.011 | 2.2 |
| A1 | 100 | 0.7893 → 0.9405 | 0.7823 → 0.9160 | aalto | yes | 2.034 | 2.3 |
| A1 | 101 | 0.7661 → 0.9408 | 0.7596 → 0.9126 | aalto | yes | 2.053 | 2.3 |
| A1 | 102 | 0.7763 → 0.9383 | 0.7840 → 0.9141 | aalto | yes | 2.039 | 2.2 |
| A2 | 0 | 0.7646 → 0.9097 | 0.7717 → 0.9213 | ca159 | yes | 2.326 | 2.3 |
| A2 | 1 | 0.7584 → 0.8913 | 0.7409 → 0.9200 | ca159 | yes | 2.299 | 2.3 |
| A2 | 2 | 0.7747 → 0.9028 | 0.7708 → 0.9193 | ca159 | yes | 2.301 | 2.3 |
| A2 | 100 | 0.7794 → 0.9102 | 0.7774 → 0.9230 | ca159 | yes | 2.323 | 2.3 |
| A2 | 101 | 0.7568 → 0.8965 | 0.7485 → 0.9187 | ca159 | yes | 2.312 | 2.3 |
| A2 | 102 | 0.7676 → 0.9033 | 0.7787 → 0.9249 | ca159 | yes | 2.297 | 2.4 |
| Aalto-124 | 100 | 0.7893 → 0.9163 | 0.7823 → 0.8865 | aalto | yes | 1.569 | 2.2 |
| Aalto-124 | 101 | 0.7661 → 0.9101 | 0.7596 → 0.8737 | aalto | yes | 1.568 | 2.0 |
| Aalto-124 | 102 | 0.7763 → 0.9209 | 0.7840 → 0.8718 | aalto | yes | 1.597 | 2.0 |
| Aalto-1000 | 100 | 0.7893 → 0.9432 | 0.7823 → 0.8989 | aalto | yes | 2.025 | 2.1 |
| Aalto-1000 | 101 | 0.7661 → 0.9394 | 0.7596 → 0.8959 | aalto | yes | 2.046 | 2.2 |
| Aalto-1000 | 102 | 0.7763 → 0.9429 | 0.7840 → 0.9166 | aalto | yes | 1.990 | 2.3 |

Grids on the inner split (pooled AUC mean over k on the 5 inner-validation subjects; not comparable with 10-fold numbers):

| arm | steps | lr | per seed | seed mean | seed sd |
| --- | --- | --- | --- | --- | --- |
| A1 | 500 | 0.001 | 0.9326, 0.9271, 0.8567 | 0.9055 | 0.0423 |
| A1 | 500 | 0.0003 | 0.9008, 0.9253, 0.8942 | 0.9068 | 0.0164 |
| A1 | 2000 | 0.001 | 0.9192, 0.9112, 0.9081 | 0.9128 | 0.0057 |
| A1 | 2000 | 0.0003 | 0.8994, 0.9182, 0.9190 | 0.9122 | 0.0111 |
| A2 | 500 | 0.001 | 0.9396, 0.9281, 0.8487 | 0.9054 | 0.0495 |
| A2 | 500 | 0.0003 | 0.9124, 0.9243, 0.8837 | 0.9068 | 0.0209 |
| A2 | 2000 | 0.001 | 0.9054, 0.8972, 0.9176 | 0.9067 | 0.0103 |
| A2 | 2000 | 0.0003 | 0.9012, 0.9018, 0.9314 | 0.9115 | 0.0173 |

- Chosen (decision 010 rule): A1 2000 steps, lr 0.001; A2 500 steps, lr 0.001; Aalto-124 2000 steps, lr 0.001; Aalto-1000 2000 steps, lr 0.001 (dose points take A1's).

| arm | seeds | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | MAP@R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | [100, 101, 102] | 0.8459 | 0.9414 | 0.8937 (0.0023) | 0.1888 | 0.6741 | 0.4298 |
| A1 zero-shot | [100, 101, 102] | 0.7920 | 0.9162 | 0.8541 (0.0066) | 0.2281 | 0.7797 | 0.3684 |
| A2 | [100, 101, 102] | 0.8394 | 0.9397 | 0.8896 (0.0038) | 0.1922 | 0.6894 | 0.4482 |
| A2 zero-shot | [100, 101, 102] | 0.7927 | 0.9043 | 0.8485 (0.0047) | 0.2396 | 0.7844 | 0.3764 |
| Aalto-124 | [100, 101, 102] | 0.8370 | 0.9392 | 0.8881 (0.0086) | 0.1947 | 0.6907 | 0.4262 |
| Aalto-124 zero-shot | [100, 101, 102] | 0.7396 | 0.8959 | 0.8177 (0.0131) | 0.2655 | 0.7903 | 0.3621 |
| Aalto-1000 | [100, 101, 102] | 0.8388 | 0.9399 | 0.8894 (0.0005) | 0.1933 | 0.6871 | 0.4296 |
| Aalto-1000 zero-shot | [100, 101, 102] | 0.7837 | 0.9118 | 0.8478 (0.0217) | 0.2362 | 0.7870 | 0.3662 |
| A0 | [100, 101, 102, 103, 104] | 0.7745 | 0.9154 | 0.8450 (0.0077) | 0.2358 | 0.8107 | 0.3226 |
| A3 | [100, 101, 102] | 0.8428 | 0.9425 | 0.8927 (0.0041) | 0.1904 | 0.6748 | 0.4250 |

- sd_seed: A1 0.0023, A1 zero-shot 0.0066, A2 0.0038, A2 zero-shot 0.0047, Aalto-124 0.0086, Aalto-124 zero-shot 0.0131, Aalto-1000 0.0005, Aalto-1000 zero-shot 0.0217, A0 0.0077, A3 0.0041.
- A1 − A0 (decision 014, P24): **+0.0487** (threshold 0.0230), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0714, k = 200: +0.0260; guardrail worsening: eer -0.0469, fnr@tnr0.99 -0.1366).
- Distance from the threshold: +0.0257 (more than ±0.002; no A/A rerun needed).
- A2 − A0 (P25): **+0.0446** (threshold 0.0230), folds positive 10/10, seed pairings positive 3/3, **real** (k = 10: +0.0649, k = 200: +0.0243; guardrail worsening: eer -0.0435, fnr@tnr0.99 -0.1213).
- Distance from the threshold: +0.0216 (more than ±0.002; no A/A rerun needed).
- A3 − A1 (P24): **-0.0010** (threshold 0.0123), folds positive 6/10, seed pairings positive 1/3, **inconclusive** (k = 10: -0.0031, k = 200: +0.0011; guardrail worsening: eer +0.0016, fnr@tnr0.99 +0.0007).
- Distance from the threshold: -0.0133 (more than ±0.002; no A/A rerun needed).
- A3 − A2 (what Aalto adds to CA-159): **+0.0031** (threshold 0.0123), folds positive 5/10, seed pairings positive 2/3, **inconclusive** (k = 10: +0.0034, k = 200: +0.0028; guardrail worsening: eer -0.0018, fnr@tnr0.99 -0.0146).
- Distance from the threshold: -0.0092 (more than ±0.002; no A/A rerun needed).
- A1 − Aalto-1000 (dose: all − 1,000, P27): **+0.0043** (threshold 0.0110), folds positive 8/10, seed pairings positive 3/3, **inconclusive** (k = 10: +0.0071, k = 200: +0.0015; guardrail worsening: eer -0.0045, fnr@tnr0.99 -0.0130).
- Distance from the threshold: -0.0067 (more than ±0.002; no A/A rerun needed).
- Aalto-1000 − Aalto-124 (dose: 1,000 − 124): **+0.0013** (threshold 0.0259), folds positive 4/10, seed pairings positive 2/3, **inconclusive** (k = 10: +0.0018, k = 200: +0.0007; guardrail worsening: eer -0.0015, fnr@tnr0.99 -0.0036).
- Distance from the threshold: -0.0247 (more than ±0.002; no A/A rerun needed).
- A2 − Aalto-124 (P11: A2 − Aalto-124): **+0.0014** (threshold 0.0259), folds positive 7/10, seed pairings positive 1/3, **inconclusive** (k = 10: +0.0024, k = 200: +0.0005; guardrail worsening: eer -0.0025, fnr@tnr0.99 -0.0013).
- Distance from the threshold: -0.0245 (more than ±0.002; no A/A rerun needed).

| comparison | enroll_k | metric | mean difference | mean per-fold interval | intervals above 0 | intervals below 0 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 − A0 | 10 | auc | +0.0758 | [+0.0176, +0.1375] | 18/30 | 0/30 |
| A1 − A0 | 10 | eer | -0.0663 | [-0.1258, -0.0055] | 0/30 | 17/30 |
| A1 − A0 | 10 | fnr@tnr0.99 | -0.1225 | [-0.2505, -0.0275] | 0/30 | 22/30 |
| A1 − A0 | 200 | auc | +0.0300 | [+0.0048, +0.0581] | 22/30 | 0/30 |
| A1 − A0 | 200 | eer | -0.0363 | [-0.0740, +0.0007] | 0/30 | 14/30 |
| A1 − A0 | 200 | fnr@tnr0.99 | -0.1578 | [-0.3078, -0.0270] | 0/30 | 21/30 |
| A2 − A0 | 10 | auc | +0.0692 | [+0.0165, +0.1259] | 18/30 | 0/30 |
| A2 − A0 | 10 | eer | -0.0610 | [-0.1176, -0.0055] | 0/30 | 16/30 |
| A2 − A0 | 10 | fnr@tnr0.99 | -0.1093 | [-0.2316, -0.0187] | 0/30 | 21/30 |
| A2 − A0 | 200 | auc | +0.0283 | [+0.0050, +0.0539] | 21/30 | 1/30 |
| A2 − A0 | 200 | eer | -0.0348 | [-0.0681, -0.0021] | 0/30 | 18/30 |
| A2 − A0 | 200 | fnr@tnr0.99 | -0.1404 | [-0.2874, -0.0137] | 0/30 | 19/30 |
| A3 − A1 | 10 | auc | -0.0031 | [-0.0304, +0.0248] | 2/30 | 2/30 |
| A3 − A1 | 10 | eer | +0.0046 | [-0.0275, +0.0344] | 1/30 | 1/30 |
| A3 − A1 | 10 | fnr@tnr0.99 | -0.0050 | [-0.0617, +0.0549] | 1/30 | 2/30 |
| A3 − A1 | 200 | auc | +0.0011 | [-0.0091, +0.0113] | 6/30 | 3/30 |
| A3 − A1 | 200 | eer | -0.0014 | [-0.0189, +0.0157] | 0/30 | 3/30 |
| A3 − A1 | 200 | fnr@tnr0.99 | +0.0064 | [-0.0714, +0.0879] | 1/30 | 2/30 |
| A3 − A2 | 10 | auc | +0.0034 | [-0.0398, +0.0481] | 2/30 | 0/30 |
| A3 − A2 | 10 | eer | -0.0007 | [-0.0472, +0.0459] | 1/30 | 2/30 |
| A3 − A2 | 10 | fnr@tnr0.99 | -0.0182 | [-0.1008, +0.0634] | 0/30 | 2/30 |
| A3 − A2 | 200 | auc | +0.0028 | [-0.0151, +0.0205] | 4/30 | 2/30 |
| A3 − A2 | 200 | eer | -0.0030 | [-0.0293, +0.0244] | 2/30 | 3/30 |
| A3 − A2 | 200 | fnr@tnr0.99 | -0.0110 | [-0.1236, +0.1004] | 0/30 | 3/30 |
| A1 − Aalto-1000 | 10 | auc | +0.0071 | [-0.0217, +0.0369] | 3/30 | 0/30 |
| A1 − Aalto-1000 | 10 | eer | -0.0064 | [-0.0375, +0.0257] | 0/30 | 3/30 |
| A1 − Aalto-1000 | 10 | fnr@tnr0.99 | -0.0102 | [-0.0758, +0.0442] | 1/30 | 0/30 |
| A1 − Aalto-1000 | 200 | auc | +0.0015 | [-0.0092, +0.0127] | 3/30 | 3/30 |
| A1 − Aalto-1000 | 200 | eer | -0.0026 | [-0.0202, +0.0149] | 0/30 | 4/30 |
| A1 − Aalto-1000 | 200 | fnr@tnr0.99 | -0.0158 | [-0.0929, +0.0750] | 1/30 | 1/30 |
| Aalto-1000 − Aalto-124 | 10 | auc | +0.0018 | [-0.0294, +0.0335] | 4/30 | 3/30 |
| Aalto-1000 − Aalto-124 | 10 | eer | -0.0030 | [-0.0376, +0.0310] | 1/30 | 2/30 |
| Aalto-1000 − Aalto-124 | 10 | fnr@tnr0.99 | -0.0106 | [-0.0776, +0.0587] | 0/30 | 1/30 |
| Aalto-1000 − Aalto-124 | 200 | auc | +0.0007 | [-0.0126, +0.0137] | 4/30 | 3/30 |
| Aalto-1000 − Aalto-124 | 200 | eer | +0.0001 | [-0.0195, +0.0210] | 4/30 | 3/30 |
| Aalto-1000 − Aalto-124 | 200 | fnr@tnr0.99 | +0.0034 | [-0.0923, +0.0936] | 3/30 | 1/30 |
| A2 − Aalto-124 | 10 | auc | +0.0024 | [-0.0418, +0.0456] | 5/30 | 4/30 |
| A2 − Aalto-124 | 10 | eer | -0.0041 | [-0.0505, +0.0408] | 3/30 | 3/30 |
| A2 − Aalto-124 | 10 | fnr@tnr0.99 | -0.0075 | [-0.0924, +0.0765] | 0/30 | 4/30 |
| A2 − Aalto-124 | 200 | auc | +0.0005 | [-0.0200, +0.0213] | 3/30 | 4/30 |
| A2 − Aalto-124 | 200 | eer | -0.0009 | [-0.0323, +0.0296] | 2/30 | 5/30 |
| A2 − Aalto-124 | 200 | fnr@tnr0.99 | +0.0049 | [-0.1112, +0.1337] | 3/30 | 1/30 |
| A1 − baseline | 10 | auc | +0.0535 | [-0.0095, +0.1151] | 14/30 | 0/30 |
| A1 − baseline | 10 | eer | -0.0406 | [-0.1030, +0.0259] | 0/30 | 8/30 |
| A1 − baseline | 10 | fnr@tnr0.99 | -0.1835 | [-0.3136, -0.0435] | 0/30 | 25/30 |
| A1 − baseline | 200 | auc | +0.0264 | [+0.0020, +0.0564] | 18/30 | 0/30 |
| A1 − baseline | 200 | eer | -0.0212 | [-0.0618, +0.0148] | 0/30 | 5/30 |
| A1 − baseline | 200 | fnr@tnr0.99 | -0.1440 | [-0.2974, +0.0415] | 0/30 | 11/30 |
| A2 − baseline | 10 | auc | +0.0470 | [-0.0117, +0.1039] | 13/30 | 0/30 |
| A2 − baseline | 10 | eer | -0.0354 | [-0.0939, +0.0262] | 0/30 | 7/30 |
| A2 − baseline | 10 | fnr@tnr0.99 | -0.1703 | [-0.3029, -0.0324] | 0/30 | 27/30 |
| A2 − baseline | 200 | auc | +0.0247 | [+0.0005, +0.0547] | 19/30 | 0/30 |
| A2 − baseline | 200 | eer | -0.0197 | [-0.0613, +0.0156] | 0/30 | 7/30 |
| A2 − baseline | 200 | fnr@tnr0.99 | -0.1267 | [-0.2810, +0.0624] | 0/30 | 8/30 |

- Wall-clock of this record's runs (pre-training, fine-tuning, scoring): 113 min.
- Notes (added 2026-12-06): the first call was stopped by the session's 2-hour limit on a background job, with
  16 of the last fold's 24 runs done. The second call read every saved run, trained only the 8 missing runs and
  wrote this entry. Both calls ran commit `557eb36`. The wall-clock line sums the saved runs, so it counts each
  run once.
- Prediction checks (decision 014; written 2026-12-06 from the tables above):
  - **P24 held:** A1 − A0 is real (+0.0487, 10/10, 3/3). A3 − A1 is inconclusive (−0.0010, 6/10, 1/3).
  - **P25 held only as point estimates:** A2 − A0 is real (+0.0446, 10/10, 3/3) and smaller than A1 − A0
    (+0.0487). The 0.004 gap between them is far inside the noise: A3 − A1 and A3 − A2 are both inconclusive.
    The "smaller" half is not shown.
  - **P26 held:** each arm passes on its own source. On Aalto, A2's margins (+0.131 to +0.140) are below A1's
    (+0.151 to +0.175).
  - **P27 held:** all − 1,000 is inconclusive (+0.0043, 8/10, 3/3, threshold 0.0110).
  - **P11 held literally, but means nothing:** A2's mean is above Aalto-124's (0.8896 against 0.8881), yet the
    difference is +0.0014, inconclusive. CA-159 is not shown to be worth more per identity (and per window, as
    decision 014 reading 7 warns).
- Reading:
  - Every external arm lands at the same place after fine-tuning: A1 0.8937, A3 0.8927, A2 0.8896, Aalto-1000
    0.8894, Aalto-124 0.8881. All are real gains over A0 (0.8450), and no two of them can be told apart.
  - The dose curve is flat from 124 people up: 124 Aalto users (6,016 windows) give what 15,462 users
    (742,776 windows) give. Within the 5,000-step budget, the number of people is not what limits the gain. The
    confound is stated: fewer users means more passes per user.
  - Together with the shuffled control (0.8730), the picture is a label-free share of about +0.028 and an
    identity share of about +0.015 to +0.020. A few hundred people's identities are enough to get it.
  - Which source does not matter. A2's fine-tuning (500 steps, lr 0.001) differs from A3's and A1's (2,000,
    lr 0.001) and lands at the same AUC, so the fine-tuning configuration is unlikely to be the whole label-free
    share. This is descriptive and not tested.
  - No external arm beats E1 (0.9022): the best, A1, is 0.0085 below it.
- Compute (decision 007's 6-hour budget): A3, the shuffled control and this record took about 3.5 h of
  wall-clock, counting the determinism reproductions in "d7-intervals". With the D6 pilot it is about 3.9 h.
  The post-hoc run that would separate the label-free share (decision 014, "Not in this record") was not run.

## encoder-choice — A3 against E1 (WCCN) for decision 015, from saved D7 runs (2026-12-06, commit `122b6c7-dirty`)

- Command: `uv run python scripts/encoder_choice.py`. No training: A3's (and A1's, A2's, the shuffled control's) saved final runs and scores; E1 refitted per fold on the training half and checked against entry "linear" (k = 10 0.8607, k = 200 0.9436: reproduced). Primary scorer, pooled; E1 is deterministic and is paired with every seed.

Decision 007's seed rules (`compare_seeded`):

- A3 minus E1 (sd_seed A3's own): **-0.0095** (threshold 0.0123), folds positive 3/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.0179, k = 200: -0.0011; guardrail worsening: eer +0.0078, fnr@tnr0.99 +0.0043).
- A3 minus E1 (sd_seed D7's decision value, A0's): **-0.0095** (threshold 0.0231), folds positive 3/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.0179, k = 200: -0.0011; guardrail worsening: eer +0.0078, fnr@tnr0.99 +0.0043).
- E1 minus A3 (sd_seed A3's own): **+0.0095** (threshold 0.0123), folds positive 7/10, seed pairings positive 3/3, **inconclusive** (k = 10: +0.0179, k = 200: +0.0011; guardrail worsening: eer -0.0078, fnr@tnr0.99 -0.0043).
  - Per k, A3 minus E1: k = 10: -0.0179, 2/10 folds; k = 200: -0.0011, 6/10 folds.

Descriptive, other external-data arms against E1 (own sd_seed each):

- A1 minus E1: **-0.0085** (threshold 0.0110), folds positive 4/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.0148, k = 200: -0.0022; guardrail worsening: eer +0.0062, fnr@tnr0.99 +0.0036).
- A2 minus E1: **-0.0126** (threshold 0.0115), folds positive 3/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.0213, k = 200: -0.0039; guardrail worsening: eer +0.0096, fnr@tnr0.99 +0.0189).
- shuffled labels minus E1: **-0.0291** (threshold 0.0110), folds positive 0/10, seed pairings positive 0/3, **inconclusive** (k = 10: -0.0450, k = 200: -0.0133; guardrail worsening: eer +0.0267, fnr@tnr0.99 +0.0822).

Paired subject-block bootstrap of A3 − E1 (1000 replicates, 95% percentile intervals, one per fold and A3 seed, 30 in all):

| enroll_k | metric | mean difference | mean per-fold interval | intervals above 0 | intervals below 0 |
| --- | --- | --- | --- | --- | --- |
| 10 | auc | -0.0179 | [-0.0721, +0.0286] | 1/30 | 3/30 |
| 10 | eer | +0.0119 | [-0.0387, +0.0697] | 3/30 | 0/30 |
| 10 | fnr@tnr0.99 | +0.0281 | [-0.0852, +0.1498] | 4/30 | 2/30 |
| 200 | auc | -0.0011 | [-0.0244, +0.0174] | 0/30 | 4/30 |
| 200 | eer | +0.0037 | [-0.0290, +0.0363] | 0/30 | 0/30 |
| 200 | fnr@tnr0.99 | -0.0195 | [-0.1349, +0.1321] | 4/30 | 3/30 |

## cb — decision 010's C − B pooling test, as decision 016 carries it out (2026-12-06, commit `b26a851`)

- Command: `uv run python scripts/c_minus_b.py`. C = A0's saved final runs (entry "d7"; seed 100 on fold r0h0 re-run first and reproduced exactly). B = the same recipe with mean-only pooling (500 steps, lr 0.0003, P = 12, K = 4, seeds [100, 101, 102, 103, 104]), 50 runs, 13 min in this call. Primary scorer, pooled.
- B's final training loss (last 50 steps, mean over folds) per seed: 100: 1.453, 101: 1.446, 102: 1.479, 103: 1.408, 104: 1.397.
- sd_seed: B 0.0071, C 0.0077; decision sd_seed 0.0077.

Decision 007's seed rules (`compare_seeded`):

- B minus C (decision: B replaces C only if real): **-0.0166** (threshold 0.0230), folds positive 0/10, seed pairings positive 0/5, **inconclusive** (k = 10: -0.0161, k = 200: -0.0170; guardrail worsening: eer +0.0145, fnr@tnr0.99 +0.0467).
- C minus B: **+0.0166** (threshold 0.0230), folds positive 10/10, seed pairings positive 5/5, **inconclusive** (k = 10: +0.0161, k = 200: +0.0170; guardrail worsening: eer -0.0145, fnr@tnr0.99 -0.0467).
  - Per k, B minus C (seed-averaged): k = 10: -0.0161, 1/10 folds; k = 200: -0.0170, 0/10 folds.

Paired subject-block bootstrap of B − C (1000 replicates, 95% percentile intervals, one per fold and seed, 50 in all):

| enroll_k | metric | mean difference | mean per-fold interval | intervals above 0 | intervals below 0 |
| --- | --- | --- | --- | --- | --- |
| 10 | auc | -0.0161 | [-0.0447, +0.0116] | 1/50 | 14/50 |
| 10 | eer | +0.0128 | [-0.0172, +0.0432] | 7/50 | 2/50 |
| 10 | fnr@tnr0.99 | +0.0287 | [-0.0126, +0.0798] | 10/50 | 0/50 |
| 200 | auc | -0.0170 | [-0.0320, -0.0041] | 2/50 | 33/50 |
| 200 | eer | +0.0162 | [-0.0017, +0.0352] | 24/50 | 2/50 |
| 200 | fnr@tnr0.99 | +0.0646 | [-0.0025, +0.1464] | 30/50 | 0/50 |

## d8 — robustness to missing and noisy test timings, decision 017 (2026-12-07, commit `701867e`)

- Command: `uv run python scripts/d8_robustness.py`. Development CV, 10 folds; test attempts perturbed, enrolment clean; 3 draws per level, common random numbers; primary scorer for encoders, pooled. Clean results reproduce the logs (baseline, E1) and the saved D7 runs exactly (A0 default seeds 100-102, A3 seeds 100-102), else the script stops. GRU runs: 150, 59 min in this call.
- Realised missing shares (first draw): p = 0.1: encoder inputs 0.105, baseline columns 0.137; p = 0.2: encoder inputs 0.211, baseline columns 0.266; p = 0.3: encoder inputs 0.316, baseline columns 0.388; p = 0.5: encoder inputs 0.526, baseline columns 0.609.

Decision 1, E1's missing-value rule (decision 002; mean over k, draws and p in {0.1, 0.2, 0.3, 0.5}):

- E1 (b) conditional mean minus (a) mean fill: **+0.0044**, folds positive 8/10, **inconclusive** (k = 10: +0.0072, k = 200: +0.0016; guardrail worsening: eer -0.0002, fnr@tnr0.99 -0.0241).

Decision 2, decision 008 item 5 (decision 007's seed rules; mean over k, draws and all five p; in brackets the same comparison at p = 0, the item's guardrail):

- default minus no_indicator: **-0.0013**, folds positive 4/10, seed pairings positive 1/3, threshold 0.0147, **inconclusive** (k = 10: -0.0011, k = 200: -0.0015; guardrail worsening: eer +0.0009, fnr@tnr0.99 +0.0094).
  - at p = 0: -0.0005 (4/10)
- default minus no_masking: **+0.0068**, folds positive 7/10, seed pairings positive 2/3, threshold 0.0150, **inconclusive** (k = 10: -0.0016, k = 200: +0.0152; guardrail worsening: eer -0.0039, fnr@tnr0.99 +0.0099).
  - at p = 0: -0.0130 (2/10)
- default minus neither: **-0.0034**, folds positive 5/10, seed pairings positive 1/3, threshold 0.0166, **inconclusive** (k = 10: -0.0132, k = 200: +0.0065; guardrail worsening: eer +0.0052, fnr@tnr0.99 +0.0186).
  - at p = 0: -0.0159 (1/10)

Curves (pooled AUC; change from the model's own clean value, folds mean):

| model | axis | level | AUC k = 10 | AUC k = 200 | AUC mean over k | change from clean | folds worse | seeds worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | missing | 0 | 0.7924 | 0.9150 | 0.8537 | +0.0000 | 0/10 |  |
| baseline | missing | 0.1 | 0.7872 | 0.9118 | 0.8495 | -0.0042 | 10/10 |  |
| baseline | missing | 0.2 | 0.7814 | 0.9077 | 0.8446 | -0.0091 | 10/10 |  |
| baseline | missing | 0.3 | 0.7741 | 0.9026 | 0.8383 | -0.0154 | 10/10 |  |
| baseline | missing | 0.5 | 0.7568 | 0.8884 | 0.8226 | -0.0311 | 10/10 |  |
| baseline | noise | 0 | 0.7924 | 0.9150 | 0.8537 | +0.0000 | 0/10 |  |
| baseline | noise | 0.005 | 0.7817 | 0.9045 | 0.8431 | -0.0106 | 10/10 |  |
| baseline | noise | 0.01 | 0.7556 | 0.8753 | 0.8154 | -0.0383 | 10/10 |  |
| baseline | noise | 0.02 | 0.6936 | 0.7948 | 0.7442 | -0.1095 | 10/10 |  |
| baseline | noise | 0.04 | 0.6132 | 0.6780 | 0.6456 | -0.2081 | 10/10 |  |
| baseline | quantise | 0 | 0.7924 | 0.9150 | 0.8537 | +0.0000 | 0/10 |  |
| baseline | quantise | 0.008 | 0.7900 | 0.9129 | 0.8514 | -0.0023 | 10/10 |  |
| baseline | quantise | 0.016 | 0.7825 | 0.9058 | 0.8441 | -0.0096 | 10/10 |  |
| e1_a | missing | 0 | 0.8607 | 0.9436 | 0.9022 | +0.0000 | 0/10 |  |
| e1_a | missing | 0.1 | 0.8495 | 0.9351 | 0.8923 | -0.0099 | 10/10 |  |
| e1_a | missing | 0.2 | 0.8368 | 0.9240 | 0.8804 | -0.0217 | 10/10 |  |
| e1_a | missing | 0.3 | 0.8214 | 0.9107 | 0.8660 | -0.0361 | 10/10 |  |
| e1_a | missing | 0.5 | 0.7812 | 0.8716 | 0.8264 | -0.0758 | 10/10 |  |
| e1_a | noise | 0 | 0.8607 | 0.9436 | 0.9022 | +0.0000 | 0/10 |  |
| e1_a | noise | 0.005 | 0.8546 | 0.9387 | 0.8967 | -0.0055 | 10/10 |  |
| e1_a | noise | 0.01 | 0.8383 | 0.9234 | 0.8809 | -0.0213 | 10/10 |  |
| e1_a | noise | 0.02 | 0.7925 | 0.8726 | 0.8325 | -0.0696 | 10/10 |  |
| e1_a | noise | 0.04 | 0.7122 | 0.7712 | 0.7417 | -0.1605 | 10/10 |  |
| e1_a | quantise | 0 | 0.8607 | 0.9436 | 0.9022 | +0.0000 | 0/10 |  |
| e1_a | quantise | 0.008 | 0.8594 | 0.9425 | 0.9010 | -0.0012 | 10/10 |  |
| e1_a | quantise | 0.016 | 0.8553 | 0.9394 | 0.8974 | -0.0048 | 10/10 |  |
| e1_b | missing | 0 | 0.8607 | 0.9436 | 0.9022 | +0.0000 | 0/10 |  |
| e1_b | missing | 0.1 | 0.8513 | 0.9349 | 0.8931 | -0.0091 | 10/10 |  |
| e1_b | missing | 0.2 | 0.8409 | 0.9242 | 0.8825 | -0.0196 | 10/10 |  |
| e1_b | missing | 0.3 | 0.8285 | 0.9117 | 0.8701 | -0.0321 | 10/10 |  |
| e1_b | missing | 0.5 | 0.7969 | 0.8770 | 0.8370 | -0.0652 | 10/10 |  |
| e1_b | noise | 0 | 0.8607 | 0.9436 | 0.9022 | +0.0000 | 0/10 |  |
| e1_b | noise | 0.005 | 0.8546 | 0.9387 | 0.8967 | -0.0055 | 10/10 |  |
| e1_b | noise | 0.01 | 0.8383 | 0.9234 | 0.8809 | -0.0213 | 10/10 |  |
| e1_b | noise | 0.02 | 0.7925 | 0.8726 | 0.8325 | -0.0696 | 10/10 |  |
| e1_b | noise | 0.04 | 0.7122 | 0.7712 | 0.7417 | -0.1605 | 10/10 |  |
| e1_b | quantise | 0 | 0.8607 | 0.9436 | 0.9022 | +0.0000 | 0/10 |  |
| e1_b | quantise | 0.008 | 0.8594 | 0.9425 | 0.9010 | -0.0012 | 10/10 |  |
| e1_b | quantise | 0.016 | 0.8553 | 0.9394 | 0.8974 | -0.0048 | 10/10 |  |
| default | missing | 0 | 0.7702 | 0.9115 | 0.8408 | +0.0000 | 0/10 | 0/3 |
| default | missing | 0.1 | 0.7630 | 0.9027 | 0.8329 | -0.0080 | 10/10 | 3/3 |
| default | missing | 0.2 | 0.7541 | 0.8901 | 0.8221 | -0.0187 | 10/10 | 3/3 |
| default | missing | 0.3 | 0.7435 | 0.8738 | 0.8087 | -0.0322 | 10/10 | 3/3 |
| default | missing | 0.5 | 0.7109 | 0.8255 | 0.7682 | -0.0726 | 10/10 | 3/3 |
| default | noise | 0 | 0.7702 | 0.9115 | 0.8408 | +0.0000 | 0/10 | 0/3 |
| default | noise | 0.005 | 0.7669 | 0.9056 | 0.8363 | -0.0046 | 10/10 | 3/3 |
| default | noise | 0.01 | 0.7580 | 0.8882 | 0.8231 | -0.0177 | 10/10 | 3/3 |
| default | noise | 0.02 | 0.7299 | 0.8323 | 0.7811 | -0.0597 | 10/10 | 3/3 |
| default | noise | 0.04 | 0.6729 | 0.7334 | 0.7032 | -0.1377 | 10/10 | 3/3 |
| default | quantise | 0 | 0.7702 | 0.9115 | 0.8408 | +0.0000 | 0/10 | 0/3 |
| default | quantise | 0.008 | 0.7695 | 0.9103 | 0.8399 | -0.0009 | 10/10 | 3/3 |
| default | quantise | 0.016 | 0.7672 | 0.9065 | 0.8368 | -0.0040 | 10/10 | 3/3 |
| no_indicator | missing | 0 | 0.7708 | 0.9118 | 0.8413 | +0.0000 | 0/10 | 0/3 |
| no_indicator | missing | 0.1 | 0.7644 | 0.9043 | 0.8344 | -0.0069 | 10/10 | 3/3 |
| no_indicator | missing | 0.2 | 0.7561 | 0.8928 | 0.8244 | -0.0169 | 10/10 | 3/3 |
| no_indicator | missing | 0.3 | 0.7453 | 0.8767 | 0.8110 | -0.0303 | 10/10 | 3/3 |
| no_indicator | missing | 0.5 | 0.7105 | 0.8254 | 0.7680 | -0.0733 | 10/10 | 3/3 |
| no_indicator | noise | 0 | 0.7708 | 0.9118 | 0.8413 | +0.0000 | 0/10 | 0/3 |
| no_indicator | noise | 0.005 | 0.7682 | 0.9069 | 0.8376 | -0.0037 | 10/10 | 3/3 |
| no_indicator | noise | 0.01 | 0.7612 | 0.8925 | 0.8268 | -0.0145 | 10/10 | 3/3 |
| no_indicator | noise | 0.02 | 0.7387 | 0.8454 | 0.7921 | -0.0492 | 10/10 | 3/3 |
| no_indicator | noise | 0.04 | 0.6878 | 0.7535 | 0.7206 | -0.1207 | 10/10 | 3/3 |
| no_indicator | quantise | 0 | 0.7708 | 0.9118 | 0.8413 | +0.0000 | 0/10 | 0/3 |
| no_indicator | quantise | 0.008 | 0.7702 | 0.9108 | 0.8405 | -0.0008 | 10/10 | 3/3 |
| no_indicator | quantise | 0.016 | 0.7684 | 0.9075 | 0.8380 | -0.0033 | 10/10 | 3/3 |
| no_masking | missing | 0 | 0.7913 | 0.9164 | 0.8539 | +0.0000 | 0/10 | 0/3 |
| no_masking | missing | 0.1 | 0.7765 | 0.9015 | 0.8390 | -0.0148 | 10/10 | 3/3 |
| no_masking | missing | 0.2 | 0.7589 | 0.8795 | 0.8192 | -0.0347 | 10/10 | 3/3 |
| no_masking | missing | 0.3 | 0.7375 | 0.8510 | 0.7943 | -0.0596 | 10/10 | 3/3 |
| no_masking | missing | 0.5 | 0.6853 | 0.7791 | 0.7322 | -0.1217 | 10/10 | 3/3 |
| no_masking | noise | 0 | 0.7913 | 0.9164 | 0.8539 | +0.0000 | 0/10 | 0/3 |
| no_masking | noise | 0.005 | 0.7855 | 0.9095 | 0.8475 | -0.0064 | 10/10 | 3/3 |
| no_masking | noise | 0.01 | 0.7696 | 0.8886 | 0.8291 | -0.0247 | 10/10 | 3/3 |
| no_masking | noise | 0.02 | 0.7259 | 0.8248 | 0.7753 | -0.0785 | 10/10 | 3/3 |
| no_masking | noise | 0.04 | 0.6568 | 0.7215 | 0.6891 | -0.1647 | 10/10 | 3/3 |
| no_masking | quantise | 0 | 0.7913 | 0.9164 | 0.8539 | +0.0000 | 0/10 | 0/3 |
| no_masking | quantise | 0.008 | 0.7900 | 0.9149 | 0.8525 | -0.0014 | 10/10 | 3/3 |
| no_masking | quantise | 0.016 | 0.7858 | 0.9103 | 0.8480 | -0.0058 | 10/10 | 3/3 |
| neither | missing | 0 | 0.7958 | 0.9177 | 0.8567 | +0.0000 | 0/10 | 0/3 |
| neither | missing | 0.1 | 0.7854 | 0.9064 | 0.8459 | -0.0108 | 10/10 | 3/3 |
| neither | missing | 0.2 | 0.7715 | 0.8887 | 0.8301 | -0.0266 | 10/10 | 3/3 |
| neither | missing | 0.3 | 0.7532 | 0.8643 | 0.8087 | -0.0480 | 10/10 | 3/3 |
| neither | missing | 0.5 | 0.7018 | 0.7940 | 0.7479 | -0.1088 | 10/10 | 3/3 |
| neither | noise | 0 | 0.7958 | 0.9177 | 0.8567 | +0.0000 | 0/10 | 0/3 |
| neither | noise | 0.005 | 0.7900 | 0.9108 | 0.8504 | -0.0063 | 10/10 | 3/3 |
| neither | noise | 0.01 | 0.7743 | 0.8902 | 0.8323 | -0.0245 | 10/10 | 3/3 |
| neither | noise | 0.02 | 0.7306 | 0.8276 | 0.7791 | -0.0777 | 10/10 | 3/3 |
| neither | noise | 0.04 | 0.6609 | 0.7255 | 0.6932 | -0.1636 | 10/10 | 3/3 |
| neither | quantise | 0 | 0.7958 | 0.9177 | 0.8567 | +0.0000 | 0/10 | 0/3 |
| neither | quantise | 0.008 | 0.7945 | 0.9162 | 0.8554 | -0.0014 | 10/10 | 3/3 |
| neither | quantise | 0.016 | 0.7904 | 0.9117 | 0.8510 | -0.0057 | 10/10 | 3/3 |
| a3 | missing | 0 | 0.8428 | 0.9425 | 0.8927 | +0.0000 | 0/10 | 0/3 |
| a3 | missing | 0.1 | 0.8357 | 0.9350 | 0.8854 | -0.0073 | 10/10 | 3/3 |
| a3 | missing | 0.2 | 0.8272 | 0.9255 | 0.8764 | -0.0163 | 10/10 | 3/3 |
| a3 | missing | 0.3 | 0.8166 | 0.9131 | 0.8649 | -0.0278 | 10/10 | 3/3 |
| a3 | missing | 0.5 | 0.7884 | 0.8767 | 0.8326 | -0.0601 | 10/10 | 3/3 |
| a3 | noise | 0 | 0.8428 | 0.9425 | 0.8927 | +0.0000 | 0/10 | 0/3 |
| a3 | noise | 0.005 | 0.8354 | 0.9364 | 0.8859 | -0.0068 | 10/10 | 3/3 |
| a3 | noise | 0.01 | 0.8148 | 0.9171 | 0.8659 | -0.0267 | 10/10 | 3/3 |
| a3 | noise | 0.02 | 0.7565 | 0.8502 | 0.8033 | -0.0893 | 10/10 | 3/3 |
| a3 | noise | 0.04 | 0.6616 | 0.7246 | 0.6931 | -0.1996 | 10/10 | 3/3 |
| a3 | quantise | 0 | 0.8428 | 0.9425 | 0.8927 | +0.0000 | 0/10 | 0/3 |
| a3 | quantise | 0.008 | 0.8413 | 0.9413 | 0.8913 | -0.0014 | 10/10 | 3/3 |
| a3 | quantise | 0.016 | 0.8362 | 0.9372 | 0.8867 | -0.0059 | 10/10 | 3/3 |

## d9 — genuine against impostor distances, figure (2026-12-07, commit `7be72d1-dirty`)

- Command: `uv run python scripts/d9_figure.py`. Saved scores only (no training): CV repeat 0, both halves (34 development subjects, each once); A3 seed 100. Figure: `docs/report/figures/d9_distances.svg`. Table view of the figure:

| model | k | genuine median | impostor median | overlap | pooled AUC | genuine n | impostor n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (scaled Manhattan) | 10 | 52.62 | 76.04 | 0.57 | 0.7897 | 6800 | 21760 |
| Baseline (scaled Manhattan) | 200 | 32.45 | 62.42 | 0.32 | 0.9127 | 6800 | 21760 |
| E1, carried (WCCN) | 10 | 1.134 | 1.406 | 0.47 | 0.8615 | 6800 | 21760 |
| E1, carried (WCCN) | 200 | 0.9537 | 1.389 | 0.25 | 0.9467 | 6800 | 21760 |
| A3 (GRU, pre-trained), seed 100 | 10 | 0.9888 | 1.316 | 0.45 | 0.8532 | 6800 | 21760 |
| A3 (GRU, pre-trained), seed 100 | 200 | 0.8123 | 1.318 | 0.29 | 0.9355 | 6800 | 21760 |
- Reading (written after the run): E1's two curves share less area than the baseline's at both k (0.47 against
  0.57; 0.25 against 0.32). Overlap and AUC do not rank A3 and E1 the same way at k = 10 (A3 overlap 0.45 but AUC
  0.853 < 0.862): overlap counts shared area, AUC counts ranked pairs. From k = 10 to k = 200 the encoders' genuine
  distances move left (E1 median 1.134 → 0.954) without narrowing (IQR 0.304 → 0.312), while the impostors stay
  (1.406 → 1.389); the baseline's genuine distances are right-skewed (skew 1.9 and 2.5) and narrow (IQR 19.6 →
  10.7), the encoders' are not skewed (−0.3 to 0.0). P39 held in part (E1 below the baseline at both k), failed
  for A3 (not between at k = 10; 0.04 from E1 at k = 200) and for the ranking; P40 held for the baseline only.

## d9 — genuine against impostor distances, figure (2026-12-07, commit `a226260-dirty`)

- Command: `uv run python scripts/d9_figure.py`. Saved scores only (no training): CV repeat 0, both halves (34 development subjects, each once); A3 seed 100. Figure: `docs/report/figures/d9_distances.svg`. Table view of the figure:

| model | k | genuine median | impostor median | overlap (mean of halves) | pooled AUC (mean of halves) | genuine n | impostor n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (scaled Manhattan) | 10 | 52.62 | 76.04 | 0.54 | 0.7934 | 6800 | 21760 |
| Baseline (scaled Manhattan) | 200 | 32.45 | 62.42 | 0.32 | 0.9122 | 6800 | 21760 |
| E1, carried (WCCN) | 10 | 1.134 | 1.406 | 0.46 | 0.8622 | 6800 | 21760 |
| E1, carried (WCCN) | 200 | 0.9537 | 1.389 | 0.25 | 0.9466 | 6800 | 21760 |
| A3 (GRU, pre-trained), seed 100 | 10 | 0.9888 | 1.316 | 0.45 | 0.8527 | 6800 | 21760 |
| A3 (GRU, pre-trained), seed 100 | 200 | 0.8123 | 1.318 | 0.28 | 0.9365 | 6800 | 21760 |
- Rerun after the Phase 2 audit (both reviewers, code only): the entry above pooled the two halves, scored by
  different models, into one AUC and one overlap, which decision 001 forbids. This entry computes both per half
  and averages them; the histograms still pool the halves, as a picture only. Changes: baseline k = 10 overlap
  0.57 → 0.54, AUC 0.790 → 0.793; the readings and the outcome of P39 and P40 do not change.

## p3-aa — A/A threshold for V1b minus V0 (2026-12-07, commit `39c5c48`)

- Command: `uv run python scripts/verifier_aa.py V1b V0 --pairs 200`. Decision 018, item 6: reference arm V0 on E1, enrolment resampled under two seeds per pair, 10 folds, no bootstrap.

```
             n_pairs  sd_10fold_mean_diff  max_abs_10fold_mean_diff  threshold  most_folds_same_sign  share_reaching_8_of_10
metric
auc              200               0.0021                    0.0060     0.0070                    10                  0.0825
eer              200               0.0025                    0.0074     0.0080                    10                  0.1075
fnr@tnr0.99      200               0.0080                    0.0230     0.0250                    10                  0.1100
fpr@tpr0.95      200               0.0076                    0.0203     0.0230                     9                  0.0925
```

- Threshold for this comparison only: **0.007** (replaces 0.011).

## p3-ladder — decision 018's verifier ladder on E1 (2026-12-07, commit `39c5c48-dirty`)

- Command: `uv run python scripts/verifier_ladder.py --log`. E1 refitted per fold (mean fill); cohort (sessions 5-8, reps 1-10), cohort templates and background (sessions 1-4, reps 1-10) from training-half subjects only. Deterministic. Development subjects only. A/A thresholds used: {'V1b|V0': 0.007}.
- PV0 check, V0 pooled AUC: k = 10 0.8607, k = 200 0.9436 (entry 'linear': 0.8607, 0.9436).

| arm | what it is | pooled AUC, mean over k |
| --- | --- | --- |
| baseline | scaled Manhattan, raw 31 features | 0.8537 |
| V0 | mean Euclidean to each unit enrolment point (current) | 0.9022 |
| V1a | cosine to the enrolment centroid | 0.9102 |
| V1b | nearest enrolment point (unit vectors) | 0.9133 |
| V2a | Euclidean to the centroid, no unit-length step | 0.7867 |
| V2b | V2a with the person's spread shrunk to 1 (n0 = 10) | 0.8511 |
| V2c | V2a with the person's spread only (n0 = 0), diagnostic | 0.8355 |
| V3 | logistic regression against the background (C = 1, balanced) | 0.9104 |
| V1b+z | nearest enrolment point (unit vectors), Z-norm | 0.9090 |
| V1b+t | nearest enrolment point (unit vectors), T-norm | 0.9204 |
| V1b+s | nearest enrolment point (unit vectors), S-norm | 0.9208 |
| V3+z | logistic regression against the background (C = 1, balanced), Z-norm | 0.9071 |
| V3+t | logistic regression against the background (C = 1, balanced), T-norm | 0.9198 |
| V3+s | logistic regression against the background (C = 1, balanced), S-norm | 0.9226 |

| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 | pooled FPR@TPR95 | per-subject mean AUC |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 10 | 0.7924 (0.0201) | 0.2831 (0.0173) | 0.9653 (0.0190) | 0.6106 (0.0594) | 0.8040 |
| baseline | 200 | 0.9150 (0.0125) | 0.1564 (0.0118) | 0.7105 (0.0542) | 0.3950 (0.0723) | 0.9106 |
| V0 | 10 | 0.8607 (0.0196) | 0.2352 (0.0239) | 0.7487 (0.0525) | 0.4844 (0.0472) | 0.8712 |
| V0 | 200 | 0.9436 (0.0101) | 0.1301 (0.0143) | 0.5923 (0.0819) | 0.2426 (0.0295) | 0.9615 |
| V1a | 10 | 0.8645 (0.0178) | 0.2264 (0.0213) | 0.7587 (0.0455) | 0.4861 (0.0491) | 0.8710 |
| V1a | 200 | 0.9559 (0.0069) | 0.1155 (0.0110) | 0.4804 (0.0700) | 0.2163 (0.0263) | 0.9608 |
| V1b | 10 | 0.8603 (0.0138) | 0.2315 (0.0171) | 0.7706 (0.0577) | 0.5068 (0.0519) | 0.8589 |
| V1b | 200 | 0.9664 (0.0051) | 0.0997 (0.0099) | 0.4108 (0.0505) | 0.1695 (0.0272) | 0.9635 |
| V2a | 10 | 0.7143 (0.0265) | 0.3468 (0.0216) | 0.8726 (0.0358) | 0.8347 (0.1062) | 0.7949 |
| V2a | 200 | 0.8590 (0.0249) | 0.2159 (0.0247) | 0.6504 (0.0661) | 0.6842 (0.0990) | 0.8797 |
| V2b | 10 | 0.8008 (0.0179) | 0.2677 (0.0165) | 0.8446 (0.0490) | 0.7283 (0.0456) | 0.7976 |
| V2b | 200 | 0.9015 (0.0150) | 0.1712 (0.0151) | 0.5916 (0.0459) | 0.5275 (0.0776) | 0.8943 |
| V2c | 10 | 0.7728 (0.0195) | 0.3085 (0.0185) | 0.8821 (0.0445) | 0.6785 (0.0485) | 0.8000 |
| V2c | 200 | 0.8981 (0.0148) | 0.1778 (0.0150) | 0.6172 (0.0418) | 0.5230 (0.0746) | 0.8952 |
| V3 | 10 | 0.8673 (0.0122) | 0.2028 (0.0141) | 0.9009 (0.0362) | 0.5339 (0.0898) | 0.8730 |
| V3 | 200 | 0.9534 (0.0057) | 0.1089 (0.0079) | 0.7108 (0.0741) | 0.1702 (0.0142) | 0.9449 |
| V1b+z | 10 | 0.8572 (0.0179) | 0.2304 (0.0206) | 0.7871 (0.0667) | 0.5421 (0.0683) | 0.8589 |
| V1b+z | 200 | 0.9609 (0.0042) | 0.1050 (0.0093) | 0.4471 (0.0472) | 0.1961 (0.0283) | 0.9635 |
| V1b+t | 10 | 0.8747 (0.0106) | 0.2069 (0.0134) | 0.8210 (0.0670) | 0.4883 (0.0434) | 0.8747 |
| V1b+t | 200 | 0.9660 (0.0057) | 0.0939 (0.0100) | 0.4565 (0.0896) | 0.1658 (0.0318) | 0.9622 |
| V1b+s | 10 | 0.8733 (0.0136) | 0.2122 (0.0156) | 0.7790 (0.0689) | 0.4992 (0.0591) | 0.8714 |
| V1b+s | 200 | 0.9683 (0.0041) | 0.0920 (0.0094) | 0.3827 (0.0693) | 0.1614 (0.0289) | 0.9669 |
| V3+z | 10 | 0.8713 (0.0144) | 0.2029 (0.0160) | 0.8240 (0.0719) | 0.5381 (0.0833) | 0.8730 |
| V3+z | 200 | 0.9428 (0.0084) | 0.1225 (0.0113) | 0.7093 (0.0901) | 0.2184 (0.0186) | 0.9449 |
| V3+t | 10 | 0.8811 (0.0109) | 0.1888 (0.0107) | 0.8681 (0.0550) | 0.4724 (0.0697) | 0.8887 |
| V3+t | 200 | 0.9586 (0.0048) | 0.1013 (0.0067) | 0.6566 (0.0615) | 0.1573 (0.0118) | 0.9537 |
| V3+s | 10 | 0.8878 (0.0120) | 0.1850 (0.0129) | 0.8396 (0.0633) | 0.4915 (0.0806) | 0.8846 |
| V3+s | 200 | 0.9573 (0.0051) | 0.1042 (0.0068) | 0.6290 (0.0933) | 0.1696 (0.0093) | 0.9522 |

**Stage A (one-class, champion rule):**

- V1a minus V0 (decides, threshold 0.011): **+0.0081** pooled AUC (mean over k), positive in 10 of 10 folds, **inconclusive** (AUC k = 10: +0.0038, k = 200: +0.0123; guardrail worsening, mean over k: eer -0.0116, fnr@tnr0.99 -0.0509; per k: k = 10: eer -0.0087, fnr@tnr0.99 +0.0100; k = 200: eer -0.0145, fnr@tnr0.99 -0.1119).
- V1b minus V0 (decides, threshold 0.007): **+0.0112** pooled AUC (mean over k), positive in 9 of 10 folds, **real** (AUC k = 10: -0.0004, k = 200: +0.0227; guardrail worsening, mean over k: eer -0.0170, fnr@tnr0.99 -0.0798; per k: k = 10: eer -0.0037, fnr@tnr0.99 +0.0219; k = 200: eer -0.0304, fnr@tnr0.99 -0.1815).
- V2a minus V1b (decides, threshold 0.011): **-0.1267** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.1460, k = 200: -0.1073; guardrail worsening, mean over k: eer +0.1157, fnr@tnr0.99 +0.1708; per k: k = 10: eer +0.1153, fnr@tnr0.99 +0.1020; k = 200: eer +0.1162, fnr@tnr0.99 +0.2396).
- V2b minus V1b (decides, threshold 0.011): **-0.0622** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.0595, k = 200: -0.0648; guardrail worsening, mean over k: eer +0.0538, fnr@tnr0.99 +0.1274; per k: k = 10: eer +0.0361, fnr@tnr0.99 +0.0741; k = 200: eer +0.0715, fnr@tnr0.99 +0.1808).
- One-class winner O = **V1b**.

Parents (decision 018, item 8; reported):

- V1a minus V0 (against its parent): **+0.0081** pooled AUC (mean over k), positive in 10 of 10 folds, **inconclusive** (AUC k = 10: +0.0038, k = 200: +0.0123; guardrail worsening, mean over k: eer -0.0116, fnr@tnr0.99 -0.0509; per k: k = 10: eer -0.0087, fnr@tnr0.99 +0.0100; k = 200: eer -0.0145, fnr@tnr0.99 -0.1119).
- V1b minus V0 (against its parent): **+0.0112** pooled AUC (mean over k), positive in 9 of 10 folds, **real** (AUC k = 10: -0.0004, k = 200: +0.0227; guardrail worsening, mean over k: eer -0.0170, fnr@tnr0.99 -0.0798; per k: k = 10: eer -0.0037, fnr@tnr0.99 +0.0219; k = 200: eer -0.0304, fnr@tnr0.99 -0.1815).
- V2a minus V1a (against its parent): **-0.1236** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.1502, k = 200: -0.0969; guardrail worsening, mean over k: eer +0.1104, fnr@tnr0.99 +0.1420; per k: k = 10: eer +0.1204, fnr@tnr0.99 +0.1139; k = 200: eer +0.1003, fnr@tnr0.99 +0.1701).
- V2b minus V2a (against its parent): **+0.0645** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0865, k = 200: +0.0425; guardrail worsening, mean over k: eer -0.0619, fnr@tnr0.99 -0.0434; per k: k = 10: eer -0.0792, fnr@tnr0.99 -0.0280; k = 200: eer -0.0446, fnr@tnr0.99 -0.0588).
- V2c minus V2b (against its parent): **-0.0157** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.0279, k = 200: -0.0034; guardrail worsening, mean over k: eer +0.0237, fnr@tnr0.99 +0.0316; per k: k = 10: eer +0.0408, fnr@tnr0.99 +0.0375; k = 200: eer +0.0066, fnr@tnr0.99 +0.0256).

**Stage B (one-class against two-class):**

- V3 minus V1b (decides, threshold 0.011): **-0.0030** pooled AUC (mean over k), positive in 4 of 10 folds, **inconclusive** (AUC k = 10: +0.0071, k = 200: -0.0130; guardrail worsening, mean over k: eer -0.0098, fnr@tnr0.99 +0.2151; per k: k = 10: eer -0.0287, fnr@tnr0.99 +0.1303; k = 200: eer +0.0092, fnr@tnr0.99 +0.3000).
- V1b minus V3 (reported): **+0.0030** pooled AUC (mean over k), positive in 6 of 10 folds, **inconclusive** (AUC k = 10: -0.0071, k = 200: +0.0130; guardrail worsening, mean over k: eer +0.0098, fnr@tnr0.99 -0.2151; per k: k = 10: eer +0.0287, fnr@tnr0.99 -0.1303; k = 200: eer -0.0092, fnr@tnr0.99 -0.3000).
- Stage-B winner W = **V1b**; loser L = V3.

**Stage C (normalisation on W = V1b):**

- V1b+z minus V1b (decides, threshold 0.011): **-0.0043** pooled AUC (mean over k), positive in 2 of 10 folds, **inconclusive** (AUC k = 10: -0.0031, k = 200: -0.0055; guardrail worsening, mean over k: eer +0.0020, fnr@tnr0.99 +0.0265; per k: k = 10: eer -0.0012, fnr@tnr0.99 +0.0166; k = 200: eer +0.0053, fnr@tnr0.99 +0.0364).
- V1b+t minus V1b (decides, threshold 0.011): **+0.0070** pooled AUC (mean over k), positive in 10 of 10 folds, **inconclusive** (AUC k = 10: +0.0144, k = 200: -0.0003; guardrail worsening, mean over k: eer -0.0152, fnr@tnr0.99 +0.0481; per k: k = 10: eer -0.0246, fnr@tnr0.99 +0.0505; k = 200: eer -0.0058, fnr@tnr0.99 +0.0457).
- V1b+s minus V1b (decides, threshold 0.011): **+0.0075** pooled AUC (mean over k), positive in 10 of 10 folds, **inconclusive** (AUC k = 10: +0.0130, k = 200: +0.0020; guardrail worsening, mean over k: eer -0.0135, fnr@tnr0.99 -0.0098; per k: k = 10: eer -0.0193, fnr@tnr0.99 +0.0084; k = 200: eer -0.0077, fnr@tnr0.99 -0.0281).
- V3+z minus V3 (reported, never selects): **-0.0033** pooled AUC (mean over k), positive in 3 of 10 folds, **inconclusive** (AUC k = 10: +0.0040, k = 200: -0.0106; guardrail worsening, mean over k: eer +0.0068, fnr@tnr0.99 -0.0391; per k: k = 10: eer +0.0001, fnr@tnr0.99 -0.0769; k = 200: eer +0.0136, fnr@tnr0.99 -0.0014).
- V3+t minus V3 (reported, never selects): **+0.0095** pooled AUC (mean over k), positive in 9 of 10 folds, **inconclusive** (AUC k = 10: +0.0137, k = 200: +0.0052; guardrail worsening, mean over k: eer -0.0108, fnr@tnr0.99 -0.0435; per k: k = 10: eer -0.0140, fnr@tnr0.99 -0.0327; k = 200: eer -0.0076, fnr@tnr0.99 -0.0542).
- V3+s minus V3 (reported, never selects): **+0.0122** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0204, k = 200: +0.0039; guardrail worsening, mean over k: eer -0.0113, fnr@tnr0.99 -0.0715; per k: k = 10: eer -0.0178, fnr@tnr0.99 -0.0613; k = 200: eer -0.0047, fnr@tnr0.99 -0.0818).
- Normalisation chosen: **none**. Final verifier: **V1b**.

**Against the baseline and V0 (reported):**

- V0 minus baseline (reported): **+0.0485** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0683, k = 200: +0.0286; guardrail worsening, mean over k: eer -0.0371, fnr@tnr0.99 -0.1674; per k: k = 10: eer -0.0479, fnr@tnr0.99 -0.2166; k = 200: eer -0.0263, fnr@tnr0.99 -0.1182).
- V1a minus baseline (reported): **+0.0565** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0721, k = 200: +0.0409; guardrail worsening, mean over k: eer -0.0487, fnr@tnr0.99 -0.2183; per k: k = 10: eer -0.0566, fnr@tnr0.99 -0.2066; k = 200: eer -0.0408, fnr@tnr0.99 -0.2301).
- V1a minus V0 (reported): **+0.0081** pooled AUC (mean over k), positive in 10 of 10 folds, **inconclusive** (AUC k = 10: +0.0038, k = 200: +0.0123; guardrail worsening, mean over k: eer -0.0116, fnr@tnr0.99 -0.0509; per k: k = 10: eer -0.0087, fnr@tnr0.99 +0.0100; k = 200: eer -0.0145, fnr@tnr0.99 -0.1119).
- V1b minus baseline (reported): **+0.0596** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0679, k = 200: +0.0513; guardrail worsening, mean over k: eer -0.0541, fnr@tnr0.99 -0.2472; per k: k = 10: eer -0.0516, fnr@tnr0.99 -0.1947; k = 200: eer -0.0567, fnr@tnr0.99 -0.2997).
- V1b minus V0 (reported): **+0.0112** pooled AUC (mean over k), positive in 9 of 10 folds, **real** (AUC k = 10: -0.0004, k = 200: +0.0227; guardrail worsening, mean over k: eer -0.0170, fnr@tnr0.99 -0.0798; per k: k = 10: eer -0.0037, fnr@tnr0.99 +0.0219; k = 200: eer -0.0304, fnr@tnr0.99 -0.1815).
- V2a minus baseline (reported): **-0.0671** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.0781, k = 200: -0.0560; guardrail worsening, mean over k: eer +0.0616, fnr@tnr0.99 -0.0764; per k: k = 10: eer +0.0638, fnr@tnr0.99 -0.0927; k = 200: eer +0.0595, fnr@tnr0.99 -0.0601).
- V2a minus V0 (reported): **-0.1155** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.1464, k = 200: -0.0846; guardrail worsening, mean over k: eer +0.0987, fnr@tnr0.99 +0.0910; per k: k = 10: eer +0.1117, fnr@tnr0.99 +0.1239; k = 200: eer +0.0858, fnr@tnr0.99 +0.0581).
- V2b minus baseline (reported): **-0.0026** pooled AUC (mean over k), positive in 4 of 10 folds, **inconclusive** (AUC k = 10: +0.0084, k = 200: -0.0135; guardrail worsening, mean over k: eer -0.0003, fnr@tnr0.99 -0.1198; per k: k = 10: eer -0.0154, fnr@tnr0.99 -0.1207; k = 200: eer +0.0148, fnr@tnr0.99 -0.1189).
- V2b minus V0 (reported): **-0.0510** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.0599, k = 200: -0.0421; guardrail worsening, mean over k: eer +0.0368, fnr@tnr0.99 +0.0476; per k: k = 10: eer +0.0325, fnr@tnr0.99 +0.0959; k = 200: eer +0.0412, fnr@tnr0.99 -0.0007).
- V2c minus baseline (reported): **-0.0182** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.0196, k = 200: -0.0169; guardrail worsening, mean over k: eer +0.0234, fnr@tnr0.99 -0.0882; per k: k = 10: eer +0.0254, fnr@tnr0.99 -0.0831; k = 200: eer +0.0214, fnr@tnr0.99 -0.0933).
- V2c minus V0 (reported): **-0.0667** pooled AUC (mean over k), positive in 0 of 10 folds, **inconclusive** (AUC k = 10: -0.0879, k = 200: -0.0455; guardrail worsening, mean over k: eer +0.0605, fnr@tnr0.99 +0.0792; per k: k = 10: eer +0.0733, fnr@tnr0.99 +0.1334; k = 200: eer +0.0477, fnr@tnr0.99 +0.0249).
- V3 minus baseline (reported): **+0.0567** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0750, k = 200: +0.0384; guardrail worsening, mean over k: eer -0.0639, fnr@tnr0.99 -0.0321; per k: k = 10: eer -0.0803, fnr@tnr0.99 -0.0644; k = 200: eer -0.0475, fnr@tnr0.99 +0.0003).
- V3 minus V0 (reported): **+0.0082** pooled AUC (mean over k), positive in 9 of 10 folds, **inconclusive** (AUC k = 10: +0.0067, k = 200: +0.0097; guardrail worsening, mean over k: eer -0.0268, fnr@tnr0.99 +0.1353; per k: k = 10: eer -0.0324, fnr@tnr0.99 +0.1521; k = 200: eer -0.0212, fnr@tnr0.99 +0.1185).
- V1b+z minus baseline (reported): **+0.0553** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0648, k = 200: +0.0459; guardrail worsening, mean over k: eer -0.0521, fnr@tnr0.99 -0.2208; per k: k = 10: eer -0.0527, fnr@tnr0.99 -0.1782; k = 200: eer -0.0514, fnr@tnr0.99 -0.2634).
- V1b+z minus V0 (reported): **+0.0069** pooled AUC (mean over k), positive in 6 of 10 folds, **inconclusive** (AUC k = 10: -0.0035, k = 200: +0.0172; guardrail worsening, mean over k: eer -0.0150, fnr@tnr0.99 -0.0534; per k: k = 10: eer -0.0048, fnr@tnr0.99 +0.0384; k = 200: eer -0.0251, fnr@tnr0.99 -0.1451).
- V1b+t minus baseline (reported): **+0.0666** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0823, k = 200: +0.0510; guardrail worsening, mean over k: eer -0.0693, fnr@tnr0.99 -0.1991; per k: k = 10: eer -0.0761, fnr@tnr0.99 -0.1443; k = 200: eer -0.0625, fnr@tnr0.99 -0.2540).
- V1b+t minus V0 (reported): **+0.0182** pooled AUC (mean over k), positive in 9 of 10 folds, **real** (AUC k = 10: +0.0140, k = 200: +0.0224; guardrail worsening, mean over k: eer -0.0322, fnr@tnr0.99 -0.0317; per k: k = 10: eer -0.0282, fnr@tnr0.99 +0.0723; k = 200: eer -0.0362, fnr@tnr0.99 -0.1358).
- V1b+s minus baseline (reported): **+0.0671** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0809, k = 200: +0.0533; guardrail worsening, mean over k: eer -0.0676, fnr@tnr0.99 -0.2571; per k: k = 10: eer -0.0708, fnr@tnr0.99 -0.1863; k = 200: eer -0.0644, fnr@tnr0.99 -0.3278).
- V1b+s minus V0 (reported): **+0.0187** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0126, k = 200: +0.0247; guardrail worsening, mean over k: eer -0.0305, fnr@tnr0.99 -0.0897; per k: k = 10: eer -0.0229, fnr@tnr0.99 +0.0303; k = 200: eer -0.0381, fnr@tnr0.99 -0.2096).
- V3+z minus baseline (reported): **+0.0533** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0789, k = 200: +0.0278; guardrail worsening, mean over k: eer -0.0571, fnr@tnr0.99 -0.0712; per k: k = 10: eer -0.0802, fnr@tnr0.99 -0.1413; k = 200: eer -0.0339, fnr@tnr0.99 -0.0012).
- V3+z minus V0 (reported): **+0.0049** pooled AUC (mean over k), positive in 5 of 10 folds, **inconclusive** (AUC k = 10: +0.0106, k = 200: -0.0008; guardrail worsening, mean over k: eer -0.0199, fnr@tnr0.99 +0.0962; per k: k = 10: eer -0.0323, fnr@tnr0.99 +0.0753; k = 200: eer -0.0076, fnr@tnr0.99 +0.1170).
- V3+t minus baseline (reported): **+0.0661** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0887, k = 200: +0.0436; guardrail worsening, mean over k: eer -0.0747, fnr@tnr0.99 -0.0755; per k: k = 10: eer -0.0943, fnr@tnr0.99 -0.0971; k = 200: eer -0.0551, fnr@tnr0.99 -0.0539).
- V3+t minus V0 (reported): **+0.0177** pooled AUC (mean over k), positive in 9 of 10 folds, **rejected by guardrail** (AUC k = 10: +0.0204, k = 200: +0.0150; guardrail worsening, mean over k: eer -0.0376, fnr@tnr0.99 +0.0919; per k: k = 10: eer -0.0463, fnr@tnr0.99 +0.1194; k = 200: eer -0.0288, fnr@tnr0.99 +0.0643).
- V3+s minus baseline (reported): **+0.0688** pooled AUC (mean over k), positive in 10 of 10 folds, **real** (AUC k = 10: +0.0954, k = 200: +0.0423; guardrail worsening, mean over k: eer -0.0752, fnr@tnr0.99 -0.1036; per k: k = 10: eer -0.0981, fnr@tnr0.99 -0.1257; k = 200: eer -0.0522, fnr@tnr0.99 -0.0815).
- V3+s minus V0 (reported): **+0.0204** pooled AUC (mean over k), positive in 10 of 10 folds, **rejected by guardrail** (AUC k = 10: +0.0271, k = 200: +0.0137; guardrail worsening, mean over k: eer -0.0380, fnr@tnr0.99 +0.0638; per k: k = 10: eer -0.0502, fnr@tnr0.99 +0.0909; k = 200: eer -0.0259, fnr@tnr0.99 +0.0367).

## p3-intervals — paired subject-bootstrap intervals for p3-ladder (2026-12-07, commit `99b6062-dirty`)

- Command: `uv run python scripts/verifier_intervals.py --log`. Per fold, 1,000 replicates, draws seeded by the fold's number; pooled AUC difference (candidate minus reference); mean of the 10 per-fold intervals; folds whose interval lies wholly below or above zero.

| candidate | reference | enroll_k | mean difference | mean interval | below 0 | above 0 |
| --- | --- | --- | --- | --- | --- | --- |
| V0 | baseline | 10 | +0.0683 | [+0.0119, +0.1324] | 0 | 7 |
| V0 | baseline | 200 | +0.0286 | [+0.0027, +0.0639] | 0 | 6 |
| V1a | V0 | 10 | +0.0038 | [-0.0011, +0.0087] | 0 | 3 |
| V1a | V0 | 200 | +0.0123 | [+0.0055, +0.0175] | 0 | 10 |
| V1a | baseline | 10 | +0.0721 | [+0.0149, +0.1356] | 0 | 7 |
| V1a | baseline | 200 | +0.0409 | [+0.0151, +0.0735] | 0 | 9 |
| V1b | V0 | 10 | -0.0004 | [-0.0195, +0.0158] | 1 | 1 |
| V1b | V0 | 200 | +0.0227 | [+0.0106, +0.0326] | 0 | 10 |
| V1b | baseline | 10 | +0.0679 | [+0.0183, +0.1232] | 0 | 9 |
| V1b | baseline | 200 | +0.0513 | [+0.0267, +0.0811] | 0 | 10 |
| V1b+s | V0 | 10 | +0.0126 | [-0.0074, +0.0326] | 0 | 3 |
| V1b+s | V0 | 200 | +0.0247 | [+0.0119, +0.0359] | 0 | 10 |
| V1b+s | V1b | 10 | +0.0130 | [+0.0020, +0.0261] | 0 | 7 |
| V1b+s | V1b | 200 | +0.0020 | [-0.0018, +0.0065] | 1 | 4 |
| V1b+s | baseline | 10 | +0.0809 | [+0.0283, +0.1391] | 0 | 9 |
| V1b+s | baseline | 200 | +0.0533 | [+0.0275, +0.0841] | 0 | 10 |
| V1b+t | V0 | 10 | +0.0140 | [-0.0086, +0.0387] | 0 | 3 |
| V1b+t | V0 | 200 | +0.0224 | [+0.0085, +0.0337] | 0 | 10 |
| V1b+t | V1b | 10 | +0.0144 | [-0.0028, +0.0351] | 0 | 3 |
| V1b+t | V1b | 200 | -0.0003 | [-0.0061, +0.0056] | 1 | 2 |
| V1b+t | baseline | 10 | +0.0823 | [+0.0258, +0.1454] | 0 | 9 |
| V1b+t | baseline | 200 | +0.0510 | [+0.0252, +0.0809] | 0 | 10 |
| V1b+z | V0 | 10 | -0.0035 | [-0.0245, +0.0162] | 1 | 0 |
| V1b+z | V0 | 200 | +0.0172 | [+0.0043, +0.0293] | 0 | 8 |
| V1b+z | V1b | 10 | -0.0031 | [-0.0139, +0.0085] | 1 | 0 |
| V1b+z | V1b | 200 | -0.0055 | [-0.0116, +0.0007] | 2 | 0 |
| V1b+z | baseline | 10 | +0.0648 | [+0.0166, +0.1182] | 0 | 6 |
| V1b+z | baseline | 200 | +0.0459 | [+0.0203, +0.0771] | 0 | 10 |
| V2a | V0 | 10 | -0.1464 | [-0.2123, -0.0711] | 10 | 0 |
| V2a | V0 | 200 | -0.0846 | [-0.1400, -0.0373] | 10 | 0 |
| V2a | V1a | 10 | -0.1502 | [-0.2153, -0.0749] | 10 | 0 |
| V2a | V1a | 200 | -0.0969 | [-0.1495, -0.0503] | 10 | 0 |
| V2a | V1b | 10 | -0.1460 | [-0.2101, -0.0706] | 10 | 0 |
| V2a | V1b | 200 | -0.1073 | [-0.1577, -0.0612] | 10 | 0 |
| V2a | baseline | 10 | -0.0781 | [-0.1421, -0.0033] | 6 | 0 |
| V2a | baseline | 200 | -0.0560 | [-0.0974, -0.0142] | 8 | 0 |
| V2b | V0 | 10 | -0.0599 | [-0.1258, -0.0066] | 7 | 0 |
| V2b | V0 | 200 | -0.0421 | [-0.0820, -0.0135] | 7 | 0 |
| V2b | V1b | 10 | -0.0595 | [-0.1180, -0.0090] | 6 | 0 |
| V2b | V1b | 200 | -0.0648 | [-0.0981, -0.0384] | 10 | 0 |
| V2b | V2a | 10 | +0.0865 | [+0.0370, +0.1282] | 0 | 10 |
| V2b | V2a | 200 | +0.0425 | [+0.0128, +0.0713] | 0 | 10 |
| V2b | baseline | 10 | +0.0084 | [-0.0314, +0.0505] | 0 | 0 |
| V2b | baseline | 200 | -0.0135 | [-0.0321, +0.0052] | 5 | 0 |
| V2c | V0 | 10 | -0.0879 | [-0.1583, -0.0199] | 7 | 0 |
| V2c | V0 | 200 | -0.0455 | [-0.0836, -0.0170] | 7 | 0 |
| V2c | V2b | 10 | -0.0279 | [-0.0697, +0.0154] | 0 | 0 |
| V2c | V2b | 200 | -0.0034 | [-0.0065, -0.0001] | 6 | 0 |
| V2c | baseline | 10 | -0.0196 | [-0.0698, +0.0316] | 1 | 0 |
| V2c | baseline | 200 | -0.0169 | [-0.0343, +0.0012] | 5 | 0 |
| V3 | V0 | 10 | +0.0067 | [-0.0308, +0.0435] | 0 | 0 |
| V3 | V0 | 200 | +0.0097 | [-0.0076, +0.0226] | 0 | 3 |
| V3 | V1b | 10 | +0.0071 | [-0.0272, +0.0445] | 0 | 0 |
| V3 | V1b | 200 | -0.0130 | [-0.0252, -0.0031] | 7 | 0 |
| V3 | baseline | 10 | +0.0750 | [+0.0095, +0.1481] | 0 | 7 |
| V3 | baseline | 200 | +0.0384 | [+0.0109, +0.0700] | 0 | 8 |
| V3+s | V0 | 10 | +0.0271 | [-0.0047, +0.0575] | 0 | 4 |
| V3+s | V0 | 200 | +0.0137 | [-0.0014, +0.0255] | 0 | 4 |
| V3+s | V3 | 10 | +0.0204 | [+0.0067, +0.0352] | 0 | 10 |
| V3+s | V3 | 200 | +0.0039 | [-0.0012, +0.0102] | 0 | 4 |
| V3+s | baseline | 10 | +0.0954 | [+0.0314, +0.1654] | 0 | 10 |
| V3+s | baseline | 200 | +0.0423 | [+0.0159, +0.0732] | 0 | 10 |
| V3+t | V0 | 10 | +0.0204 | [-0.0113, +0.0524] | 0 | 2 |
| V3+t | V0 | 200 | +0.0150 | [-0.0015, +0.0283] | 0 | 5 |
| V3+t | V3 | 10 | +0.0137 | [-0.0040, +0.0318] | 0 | 2 |
| V3+t | V3 | 200 | +0.0052 | [-0.0041, +0.0160] | 0 | 2 |
| V3+t | baseline | 10 | +0.0887 | [+0.0253, +0.1590] | 0 | 10 |
| V3+t | baseline | 200 | +0.0436 | [+0.0187, +0.0724] | 0 | 9 |
| V3+z | V0 | 10 | +0.0106 | [-0.0216, +0.0420] | 0 | 0 |
| V3+z | V0 | 200 | -0.0008 | [-0.0157, +0.0113] | 2 | 1 |
| V3+z | V3 | 10 | +0.0040 | [-0.0115, +0.0207] | 0 | 0 |
| V3+z | V3 | 200 | -0.0106 | [-0.0187, -0.0022] | 8 | 0 |
| V3+z | baseline | 10 | +0.0789 | [+0.0144, +0.1509] | 0 | 7 |
| V3+z | baseline | 200 | +0.0278 | [-0.0003, +0.0620] | 0 | 5 |

## p4-eval — the one evaluation run (2026-12-07, commit `5389c91`, code equal to tag `pre-eval-freeze` = `f0e5d15`)

- Not a development-CV configuration: the single run on the 17 evaluation subjects frozen by decision 019, logged
  here so the record is complete. Command: `make eval`; ~20 min; exit 0; no resumption. Outputs `outputs/eval/`;
  deliverables `outputs/scores/{baseline,final}_scores.csv` (rescored with `evaluate.py`: identical tables).
- Pooled, subject-block bootstrap 95% intervals (2,000, seed 2029):

| Model | k | AUC | FPR@TPR95 | FNR@TNR99 | EER |
| --- | --- | --- | --- | --- | --- |
| baseline | 10 | 0.7755 [0.6871, 0.8612] | 0.5655 [0.3988, 0.6962] | 0.9935 [0.9094, 0.9988] | 0.2867 [0.2052, 0.3670] |
| baseline | 200 | 0.8999 [0.8503, 0.9377] | 0.4131 [0.2901, 0.5403] | 0.7500 [0.5753, 0.8871] | 0.1804 [0.1296, 0.2360] |
| final (E1 + V1b) | 10 | 0.8453 [0.7661, 0.9075] | 0.5993 [0.3613, 0.7287] | 0.8812 [0.8082, 0.9276] | 0.2335 [0.1633, 0.3108] |
| final (E1 + V1b) | 200 | 0.9512 [0.9233, 0.9713] | 0.2313 [0.1365, 0.3687] | 0.4929 [0.3800, 0.6074] | 0.1209 [0.0898, 0.1579] |
| A0 (5 seeds, mean; range) | 10 | 0.7736 (0.7596-0.7833) | 0.6454 | 0.9004 | 0.3041 |
| A0 | 200 | 0.8962 (0.8865-0.9056) | 0.4519 | 0.7049 | 0.1880 |
| A3 (3 seeds, mean; range) | 10 | 0.8444 (0.8317-0.8595) | 0.5437 | 0.8183 | 0.2443 |
| A3 | 200 | 0.9435 (0.9385-0.9519) | 0.2869 | 0.5741 | 0.1278 |

- Final − baseline (paired): AUC +0.0698 [+0.0038, +0.1442] (k = 10), +0.0513 [+0.0278, +0.0800] (k = 200);
  FNR@TNR99 −0.1124 [−0.1771, −0.0294], −0.2571 [−0.3715, −0.1176].
- A3 − A0 per seed pair, AUC: seed 100 +0.063 [+0.014, +0.130] / +0.042 [+0.016, +0.078]; seed 101 +0.059
  [−0.002, +0.126] / +0.061 [+0.036, +0.091]; seed 102 +0.076 [+0.026, +0.138] / +0.033 [+0.015, +0.052] (k = 10 / 200).
- Realised at frozen thresholds: TNR99 → FPR 0.0056 (k = 10), 0.0067 (k = 200); TPR95 → TPR 0.915, 0.923.
- Robustness (pooled AUC mean over k, change from clean, 3 draws): baseline 0.838 → missing 50% −0.036, noise 20 ms
  −0.091; final 0.898 → −0.114, −0.106. Full grid `outputs/eval/robustness.csv`.
- Post hoc: `scripts/eval_subject_analysis.py` → `outputs/eval/subject_analysis.csv` (decision 019, prediction check).

## repro — fresh-clone reproduction of the headline path (2026-12-08, `main` at `6035f6e`)

- Purpose: check that the README's reproduction steps rebuild the results. No new configuration; nothing selected.
- Fresh clone, 4 CPU cores, no GPU, Python 3.13.18; 67 min in total. Re-run and identical to the logged entries
  (script-written parts; notes added by hand after the original runs are not rewritten): `baseline`, `A/A`
  (200 pairs; bar 0.011), decision 001's Killourhy & Maxion table, `linear` (E1 0.8607 / 0.9436), `p3-aa`
  (bar 0.007), `p3-ladder` (all 93 table and verdict lines verbatim). `configs/thresholds.json` byte-identical.
  `make rehearsal`: all 10 equality checks pass.
- Evaluation, with the author's approval, from a worktree at `pre-eval-freeze` (decision 019, "Reproduction check"):
  both score files and 38 of 39 report tables byte-identical; `summary.json` differs only in the commit field.
- Not re-run: `ablation-enter`, `transform`, `control-by-type`, `linear-shuffled`, `p3-intervals`, and the GRU
  training entries (`gru-grid` to `d9`); their D7 outputs were restored from `backup/d7-outputs`.
