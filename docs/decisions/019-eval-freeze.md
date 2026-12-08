# 019 — Freeze record: the final system, its thresholds and the one evaluation run

- **Date:** 2026-12-07
- **Status:** accepted (2026-12-07); `configs/eval_freeze.yaml` committed and tagged
  `pre-eval-freeze`. From the tag on, nothing in this record changes.
- **Phase:** evaluation

## Question

Decision 001 keeps the 17 evaluation subjects locked until a freeze record is committed and tagged. What exactly
is frozen: the final system, how it is retrained, its operating thresholds, which models get evaluation numbers,
and which analyses the single evaluation run produces? Anything not fixed here cannot be added after the lock
opens without being reported as post hoc.

## Hypothesis and prediction (written before the experiment)

Predictions for the evaluation run, from development CV (decision 018, 10 folds):

- **PE1:** the final system's pooled AUC is 0.84-0.89 at k = 10 and 0.95-0.98 at k = 200 (dev-CV 0.8603 and
  0.9664; 17 new people, one split, so wider than the fold spread). It beats the baseline at both k, with the
  paired subject-block interval excluding 0 at k = 200.
- **PE2:** at the frozen TNR99 threshold the realised false-accept rate lies within 0.004-0.02 at both k (dev-CV
  per-fold range 0.004-0.017); at the TPR95 threshold the realised true-accept rate lies within 0.92-0.98.
- **PE3:** under decision 017's perturbations the final system loses more pooled AUC than the baseline when
  timings are missing and less under noise, as E1 did in D8 (missing 50%: E1 −0.076, baseline −0.031; noise
  20 ms: −0.070 and −0.110). It stays above the baseline at every level. (Corrected on 2026-12-07, before any
  evaluation number: the first draft said "no faster", which contradicted D8.)
- **PE4 (option (ii)):** A3 − A0, seed means, is positive at both k (dev-CV: +0.068 at k = 10, +0.027 at k = 200);
  A3 is below the final system at k = 200 (dev 0.943 against 0.966).

A miss is reported as such; nothing is re-tuned after the lock opens.

## Options considered (item 5, which models get evaluation numbers)

| Option | For | Against |
| --- | --- | --- |
| (i) Baseline and the final system only | Smallest freeze; nothing new to build | "With and without Part 1 data" stays dev-CV only (decision 015 says the report must then state that) |
| (ii) Also A0 and A3 (GRU without and with external pre-training), under V0 | Answers the brief's with/without question on evaluation subjects too | New final-fit code for both GRUs before the tag (A3 fine-tunes the saved pre-trained checkpoints, seeds 0-2; A0 trains from scratch); one more rehearsal; about an hour of work and minutes of compute |

Recommendation: (ii), because the brief asks for results with and without Part 1 data and an evaluation number is
the stronger answer; (i) is defensible if the time is better spent on the report. **The author decides.**

## Decision

1. **Final system.** E1 (WCCN on 10 hold and 9 up-down timings, mean fill; decisions 015, 017) refitted on all 34
   development subjects. Verifier V1b: score = minus the Euclidean distance from the unit-length attempt embedding
   to its nearest unit-length enrolment embedding; no score normalisation (decision 018). Each evaluation subject's
   template uses only that subject's own enrolment rows (protocol of decision 001, k = 10 and 200).
2. **Baseline.** Scaled Manhattan on the raw 31 features, unchanged (decision 001).
3. **Thresholds.** Per enrolment size, the median over the 10 development folds of each fold's pooled threshold at
   TPR 0.95 and at TNR 0.99 (`configs/thresholds.json`, `scripts/dev_thresholds.py`; an attempt is accepted when
   its score is at or above the threshold). Frozen values: k = 10: −1.2407 (TPR95), −0.6873 (TNR99); k = 200:
   −0.7937 (TPR95), −0.5121 (TNR99). The evaluation run reports the rates they realise; it never recomputes them.
4. **The one evaluation run** (`make eval`, `scripts/evaluate_final.py eval`), for each model in item 5: scores
   in the brief's format, `evaluate.py` metrics (pooled and per-subject), subject-block bootstrap intervals
   (2,000 resamples, seed 2029), the paired final − baseline difference with its interval, realised rates at the
   frozen thresholds, per-subject AUC, and decision 017's robustness grid (missing, noise, quantisation; 3 draws;
   templates fitted on clean enrolment) for the baseline and the final system.
5. **Models with evaluation numbers: option (ii), the author's decision (2026-12-07).** Besides the baseline and the
   final system, A0 and A3 get evaluation numbers, as reported rows that select nothing; they answer the brief's
   "with and without Part 1 data" on the evaluation subjects. Same recipe as their dev-CV runs (D7, decisions
   007, 010, 011), trained on the 34 development subjects:
   - **A0 (without Part 1 data):** GRU trained from scratch on CMU, 500 steps, lr 3e-4, P = 12, K = 4, timing
     scaler fitted on its own training windows; seeds 100-104.
   - **A3 (with Part 1 data):** fine-tuned from the saved pre-trained checkpoints `a3_seed{100,101,102}.pt`
     (D7 outputs on `backup/d7-outputs`; not pre-trained again), 2,000 steps, lr 1e-3, the external-data timing
     scaler; seeds 100-102.
   - Scored with V0 (mean Euclidean distance on unit embeddings), D7's primary scorer. No robustness grid.
   - Training-time masking stays on, as in the D7 runs whose development numbers the report shows (D8 later
     found that masking costs 0.013-0.016 clean AUC; changing it now would make the rows incomparable).
   - Reported per seed (scorer table, bootstrap intervals, per-subject) and as seed means with the seed range.
     With against without: A3 − A0 paired subject-bootstrap interval for each seed pair (100, 101, 102), same
     bootstrap settings as item 4. The same steps with twice the identities is the plan's "final retraining".
6. **What may not happen after the tag:** no change to the system, thresholds, seeds or analyses; a bug fix that
   changes a number is reported with both numbers.

## Experiment

The draft lives at `configs/eval_freeze.draft.json`, a path the lock never reads; freezing writes the final record
to `configs/eval_freeze.yaml`.

Dress rehearsal (`make rehearsal`): the same script in a development-only mode on fold r0h0, with the draft
record; it must reproduce the ladder's saved scores for the baseline and V1b exactly, and A0's and A3's scores
for every seed must equal D7's saved scores for that fold exactly. Independent leakage audit of the Phase 3 code
(code only, no results).

## Evidence

- **Dress rehearsal, 2026-12-07** (`make rehearsal`, draft record, development fold r0h0, commit `291203f`):
  every output written; 28,560 rows per score file, 840 per subject and k; the baseline's and V1b's scores equal the
  ladder's saved scores for that fold exactly; the robustness grid (30 perturbed copies) ran for both systems. Its
  realised rates at the frozen thresholds (k = 10: FPR 0.0095 at TNR99, TPR 0.945 at TPR95; k = 200: 0.0112 and
  0.961) are not an out-of-sample check, since fold r0h0 is one of the ten folds whose median set the thresholds.
- **Leakage audit, 2026-12-07** (independent sub-agent, code and rules only; two earlier attempts were cut off by
  worker restarts and returned nothing). No blocking finding. Dev-CV isolation, the evaluation path, the lock and
  the threshold convention (accept at or above) all verified with file:line evidence. Four should-fix items,
  applied with tests (`tests/test_final.py`, 393/393 passing): (1) the record now names `thresholds_verifier`, and
  the run refuses thresholds of another verifier or ones that differ from `configs/thresholds.json`; (2) the run
  refuses a `models` list it would not score; (3) eval refuses a record still marked DRAFT; (4) **the lock now
  covers code too:** eval refuses to run if `src`, `scripts`, `configs`, `evaluate.py`, `pyproject.toml` or
  `uv.lock` differ from the tag, and writes the commit id into its summary. Rehearsal after the fixes: scores still
  equal the ladder's exactly.

- **Option (ii) path, 2026-12-07.** `final.score_encoder` trains A0 and A3 through `encoder_cv.run_fold`, the D7
  code path, on the training subjects only. A second independent review (code only) found no leak and confirmed
  the recipe and the A3 − A0 direction; its three suggestions were applied: torch fixed at 4 threads as in D7;
  each cached seed carries a fingerprint (training and scored subjects, recipe, checkpoint hash) and is reused
  only on a match; the record freezes the sha256 of `a3_seed{100,101,102}.pt` and the run refuses any other file.
  **Rehearsal (fold r0h0, draft record with option (ii) and the hashes):** the baseline's and V1b's scores equal
  the ladder's, and every A0 seed (100-104) and A3 seed (100-102) equals D7's saved scores for that fold exactly.
  398 tests pass.
- **Needed at evaluation time:** the external data (`make data-external parse-external`) for A3's scaler and the
  restored D7 outputs (`outputs/d7/`, from `backup/d7-outputs`) for its checkpoints.

## Risks and follow-ups

- One split of 17 people: the evaluation interval, not the point estimate, is the result.
- **Score scale (audit note).** The thresholds come from fold systems whose E1 was fitted on 17 people; the final
  E1 is fitted on 34. WCCN fixes the within-person scale and V1b's distances live on the unit sphere, so the shift
  should be small, but it is untested; the realised rates at the frozen thresholds (PE2) will show it.
- **Threshold spread (audit note).** The 0.4-1.7% realised false-accept range was measured on the same folds that
  set the median, so it is narrower than what new people will show.
- V1b's development gain over V0 is all at k = 200 (decision 018); at k = 10 the report should expect no gain.
- The thresholds come from pooled development scores of 17-person halves; a population shift on the evaluation
  subjects moves the realised rates, which is what PE2 checks.

## Prediction check (the one evaluation run, 2026-12-07)

Appended after the run; nothing above changes. The tag `pre-eval-freeze` was pushed from the author's machine; it was
verified on GitHub that it points at `f0e5d15` and that `src`, `scripts`, `configs`, `evaluate.py`,
`pyproject.toml` and `uv.lock` equalled it before `make eval` (run from `5389c91`, which only adds working notes to
the tagged commit; the summary records that id). One run, exit 0, about 20 minutes; no worker restart, nothing
resumed. Outputs in `outputs/eval/`; `outputs/scores/{baseline,final}_scores.csv` rescored with `evaluate.py`
give the same tables. Intervals: subject-block bootstrap, 2,000 resamples, seed 2029.

| ID | Prediction | Observed | Outcome |
| --- | --- | --- | --- |
| PE1 | Final pooled AUC 0.84-0.89 (k = 10), 0.95-0.98 (k = 200); beats the baseline at both k; paired interval excludes 0 at k = 200 | 0.845 [0.766, 0.907] and 0.951 [0.923, 0.971]. Final − baseline: +0.070 [+0.004, +0.144] at k = 10, +0.051 [+0.028, +0.080] at k = 200 | **Held**, both points just inside the low end of their bands |
| PE2 | At the TNR99 threshold, realised FPR 0.004-0.02 at both k; at the TPR95 threshold, realised TPR 0.92-0.98 | TNR99: FPR 0.0056 (k = 10), 0.0067 (k = 200). TPR95: TPR 0.915 (k = 10), 0.923 (k = 200) | **Held for TNR99; missed at k = 10 for TPR95** (0.915, 0.005 below the band); k = 200 inside by 0.003. Both TPRs fall short of 0.95: the frozen thresholds reject about 8% of genuine attempts instead of 5% |
| PE3 | Final loses more than the baseline with missing timings and less under noise; stays above the baseline at every level | Change in pooled AUC (mean over k): missing 50% −0.114 against −0.036; noise 20 ms −0.106 against −0.091. At 50% missing the final system (0.784) falls **below** the baseline (0.802); everywhere else it stays above | **Missed in two of three parts.** The missing-timings direction held; under noise the final system lost slightly more than the baseline (it lost less on development folds), and its lead does not survive 50% missing (it was +0.004 on development) |
| PE4 | A3 − A0 seed means positive at both k; A3 below the final system at k = 200 | A3 − A0 seed means: +0.071 (k = 10; 0.844 against 0.774), +0.047 (k = 200; 0.943 against 0.896). Paired intervals per seed pair exclude 0 in 5 of 6 cases (seed 101 at k = 10: +0.059 [−0.002, +0.126]). A3 0.943 against final 0.951 at k = 200 | **Held** |

**What the misses mean.** PE2: the thresholds were set on systems fitted on 17 people and applied to one fitted on
34; the realised false-accept rates stayed close to 1% (the security point transfers), while genuine acceptance came
out about 3 points short of 95% (the usability point drifts, as the audit note on score scale warned). PE3: the
development robustness gap at 50% missing was already within noise (+0.004); on 17 new people it reversed. Mean
filling is the known weak point (decision 017); the noise result says E1's development advantage under noise was
not a property of the method that carries over. Nothing is re-tuned.

**Per-subject (post hoc, `scripts/eval_subject_analysis.py`, written after the run).** Hypothesis written before
the check: the hardest subjects are those whose typing speed drifted most between enrolment and test. **Rejected**
(Spearman of per-subject AUC with |drift| −0.09 to +0.26, either model, either k). What the hardest subjects share
instead (descriptive; 20 rank correlations tried on 17 people): at k = 200 they are the fastest typists (Spearman of
AUC with enrolment typing time +0.78 final, +0.75 baseline, p ≤ 0.001, surviving a Bonferroni correction for the
20; at k = 10, using the ten enrolment rows, +0.58 to +0.66, p 0.004-0.016, not surviving), and their AUC loss is
spread over many impostors (worst impostor 12-31% of misordered pairs for the hardest five, 30-69% for the easiest
five at k = 200; a decomposition of AUC, not an independent cause). An independent code review (code only) found
no bug in a reported number; its should-fix points (k-specific enrolment statistics, error sources from each
model's own scores, ties counted half with a check against the scorer's AUC) were applied before these numbers. Per-subject AUC (final) spans 0.44-0.98 at k = 10 and 0.75-1.00 at k = 200; dropping the four hardest subjects
raises pooled AUC by +0.067 (k = 10) and +0.019 (k = 200). Which of these few subjects a bootstrap draw repeats or
leaves out is what sets the interval width.

## Reproduction check (2026-12-08)

Appended; nothing above changes. The evaluation was re-run once as a reproduction check
of the frozen code, not as a second evaluation: a fresh clone of `main` (`6035f6e`), a git worktree at
`pre-eval-freeze` (`f0e5d15`), the A3 checkpoints restored from `backup/d7-outputs` (their sha256 checked by the
run), `make eval` (exit 0, 14 min on 4 cores). Both `scores.csv` deliverables and 38 of the 39 tables in
`docs/report/tables/` came out byte-identical; `summary.json` differs only in its `commit` field (the original run
started from `5389c91`, the tag plus working notes). The per-subject analysis reproduced exactly. No number was used to
select or change anything. The steps are in the README, "Reproducing the results".
