# 002 — Selection metric and the smallest difference treated as real

- **Date:** 2026-12-03
- **Status:** accepted (2026-12-03); settles section 3 of decision 001
- **Phase:** protocol

## Question

Every later step asks "is the candidate better than the reference?" on development
cross-validation (decision 001: 10 folds, each a 17-subject validation half). Before any such
comparison we fix (1) which number decides, (2) which numbers may veto, and (3) how large a
difference must be before we call it real rather than chance.

## Hypothesis and prediction (written before the experiment)

Decision 001 named pooled AUC averaged over `enroll_k ∈ {10, 200}` as the candidate primary metric,
with FPR@TPR95 and FNR@TNR99 as guardrails. We expected the operating-point metrics to be noisier
than AUC, because each rests on the tail of one class: FPR@TPR95 on the 5% lowest genuine scores,
FNR@TNR99 on the 1% highest impostor scores. If a metric's chance differences were as large as the
improvements we hope to detect (around 0.01 AUC), it could not serve for selection.

## Options considered

| Option | For | Against |
| --- | --- | --- |
| **A. Pooled AUC, mean over k** | Lowest relative noise; threshold-free; uses the whole ranking | Shows little of the cost of one global threshold (P5, decision 001) |
| B. Pooled EER, mean over k | Even more stable; sensitive to the global threshold | One point of the ROC; not one of the brief's two business operating points |
| C. Pooled FNR@TNR99, mean over k | The brief's security operating point | Three times AUC's chance spread relative to signal; near its ceiling at k = 10 (0.965), so it barely moves there |
| D. Pooled FPR@TPR95, mean over k | The brief's convenience operating point | Noisiest by far; in the A/A test one pair of equal arms differed in the same direction in 10 of 10 folds |

## Experiment

**A/A test** (`scripts/aa_test.py`, commit `1530aa3`). Two arms of the scaled Manhattan baseline,
each fitting every template on its enrolment rows drawn with replacement under its own seed
(`keystroke.eval.aa`). The arms are equally good by construction, so their true difference is
zero. Both arms are resampled because a resampled arm against the plain detector would be worse
on purpose (a resampled template holds about 63% distinct attempts). Five arm pairs × 10 folds;
each fold's difference with a paired subject-block bootstrap (1,000 replicates). Development
subjects only.

**Baseline spread** from `make dev-baseline` (commit `21047e5`, `docs/experiments.md`).

## Evidence

Per enrolment size, 50 intervals per row (5 pairs × 10 folds):

| enroll_k | Metric | Coverage of 0 | sd of per-fold difference | Mean CI width | Largest abs 10-fold mean difference |
| --- | --- | --- | --- | --- | --- |
| 10 | AUC | 0.96 | 0.0184 | 0.0778 | 0.0079 |
| 10 | FPR@TPR95 | 0.94 | 0.0752 | 0.2272 | 0.0618 |
| 10 | FNR@TNR99 | 0.96 | 0.0338 | 0.1428 | 0.0136 |
| 10 | EER | 0.98 | 0.0240 | 0.0957 | 0.0058 |
| 200 | AUC | 0.90 | 0.0031 | 0.0114 | 0.0015 |
| 200 | FPR@TPR95 | 1.00 | 0.0147 | 0.0626 | 0.0051 |
| 200 | FNR@TNR99 | 0.94 | 0.0264 | 0.0989 | 0.0123 |
| 200 | EER | 0.96 | 0.0043 | 0.0153 | 0.0021 |

The bootstrap is calibrated: intervals cover the true zero 90-100% of the time against a nominal
95% (with 50 intervals, about ±3 points is ordinary).

The number every comparison will report, the 10-fold mean of the metric averaged over both k:

| Metric (pooled, mean over k) | Baseline (sd across folds) | A/A sd of the difference | Largest A/A difference | Most folds with the same sign |
| --- | --- | --- | --- | --- |
| AUC | 0.8537 (0.0145) | 0.0027 | 0.0036 | 7 / 10 |
| EER | 0.2197 (0.0121) | 0.0015 | 0.0020 | 6 / 10 |
| FNR@TNR99 | 0.8379 (0.0287) | 0.0062 | 0.0084 | 7 / 10 |
| FPR@TPR95 | 0.5028 (0.0580) | 0.0197 | 0.0283 | 10 / 10 |

For scale: k = 200 against k = 10 differs by 0.12 AUC, about 45 times AUC's chance spread.

The prediction held: the operating-point metrics are noisier, and FPR@TPR95 is too noisy to
select with. A consistent sign across folds is not evidence on its own: the 10 folds re-split the
same 34 subjects, so they are correlated, and chance produced 10 of 10 for FPR@TPR95.

## Contribution

Not applicable: this decision fixes the measuring rule, not a model.

## Decision

1. **Primary metric:** pooled AUC on development cross-validation, the 10-fold mean of the average
   over `enroll_k ∈ {10, 200}`.
2. **A difference is real** only when both hold:
   - the primary metric improves by **more than 0.008** (about three times the A/A standard
     deviation of 0.0027, rounded up), and
   - the improvement is positive in **at least 8 of the 10 folds** (the A/A test reached 7).

   Anything less is recorded as **inconclusive**, and the simpler model is kept.
3. **Guardrails** (pooled, mean over k): a candidate that passes rule 2 is still rejected if
   **EER worsens by more than 0.005** or **FNR@TNR99 worsens by more than 0.02** (each about
   three times its own A/A standard deviation).
4. **FPR@TPR95** is always reported, because the brief asks for it, but never used to select.
5. **Both enrolment sizes are always reported separately** next to their mean, so that a model
   which helps k = 200 and hurts k = 10 cannot hide in the average.

What we give up: AUC shows little of the cost of one global threshold, which is where score
normalisation  should help; the EER and FNR@TNR99 guardrails and the per-k reporting
carry that view. A threshold of 0.008 also means an improvement of 0.005 AUC, if real, will be
called inconclusive.

## Risks and follow-ups

- **Seed noise.** This floor measures template-estimation noise of a deterministic detector.
  Learned encoders add the noise of random initialisation and batch order. On Day 3 the first
  learned model is trained with 3-5 seeds; the threshold becomes the larger of this floor and
  three times the seed standard deviation, recorded as an amendment here.
- **Rough estimate.** The A/A standard deviations come from five pairs only. If a later
  comparison lands close to 0.008, the A/A test is rerun with more pairs before the call is made.
- **Different models, different noise.** A model with much wider spread than the baseline may need
  its own A/A test; we notice this when its fold-to-fold spread clearly exceeds the baseline's.

## Sources

- Decision 001 (protocol, development cross-validation, P5 outcome).
- `docs/experiments.md`: entries "baseline" and "A/A".
- Brief, "Part 4" (metrics, pooled as the primary view).

## Amendment 1 — A/A rerun with 200 pairs (pre-registered 2026-12-04, before the run)

**Why now.** The no-learning control row (decision 008, item 1) beat the baseline by +0.0096 pooled
AUC, positive in 8 of 10 folds (`docs/experiments.md`, entry "transform"). That is within 0.002 of
the 0.008 threshold, and the threshold's standard deviation (0.0027) came from five values. The
follow-up above ("rerun with more pairs before the call is made") applies.

**Rule, fixed before the run (user's choice, 2026-12-04):**

1. Rerun `scripts/aa_test.py` with **200 pairs** and **no bootstrap** (`--pairs 200 --no-bootstrap`).
   The threshold only needs the point differences; the bootstrap costs 50 times more, and its
   calibration was already shown by the 5-pair run with 1,000 replicates. Pairs 0-4 reuse the
   original seeds, so they must reproduce the original table (sd 0.0027, max 0.0036, 7 / 10).
2. **New threshold = 3 × the new standard deviation** of the 10-fold mean of pooled AUC averaged
   over k, **rounded up to 0.001**. It replaces 0.008 in rule 2 for every later comparison,
   including the control row.
3. **The fold-sign condition stays at 8 of 10.** It is written in rule 2 and the rerun was not
   called for it. The A/A sign distribution (both directions of each pair) is reported for
   information only.
4. The guardrail limits (EER 0.005, FNR@TNR99 0.02) stay; their new spreads are reported.
5. The control-row call is then made once, with the new threshold. If inconclusive, the baseline
   stays the official bar ("the simpler model is kept"); the control row is still reported as the
   no-learning reference, and every encoder is compared with both.

**Prediction (written before the run):** the new standard deviation lands in 0.0022-0.0038, most
likely about 0.0030, giving a threshold of about 0.009-0.010. The control row's +0.0096 is then
roughly a coin flip; I lean slightly towards "inconclusive". If the folds were independent, about
5% of directed A/A pairs would reach 8 of 10; correlated folds should push the observed share above
that.

### Result (2026-12-04, run at commit `00863fe`, `docs/experiments.md`)

| Metric (pooled, mean over k) | sd of the 10-fold mean difference (5 → 200 pairs) | Largest A/A difference | Most folds with the same sign | Directed pairs reaching 8 / 10 |
| --- | --- | --- | --- | --- |
| AUC | 0.0027 → **0.0034** | 0.0098 | 9 / 10 | 5.8% |
| EER | 0.0015 → 0.0036 | 0.0095 | 9 / 10 | 2.5% |
| FNR@TNR99 | 0.0062 → 0.0069 | 0.0190 | 9 / 10 | 5.3% |
| FPR@TPR95 | 0.0197 → 0.0134 | 0.0396 | 10 / 10 | 7.3% |

- Pairs 0-4 reproduce the original table exactly, so the code computes the same number as before.
- A pair bootstrap puts the AUC standard deviation's 95% range at 0.0031-0.0037.
- **New threshold: 3 × 0.00339 = 0.0102, rounded up to 0.011.** It replaces 0.008 in rule 2
  (`keystroke.eval.compare.THRESHOLD`). Decision 007's seed rule reads as `max(0.011, 3 × sd_seed)`.
- **Control row − baseline (+0.0096, 8 / 10): inconclusive** under the new threshold. The baseline stays
  the official bar; the control row stays the no-learning reference, and encoders are compared with both.
  For the record: only 1 of 200 A/A pairs differed by 0.0096 or more in either direction. The rule is
  deliberately stricter than "rare under chance"; the call is made by the rule.
- **Prediction check:** the sd landed in the predicted range (0.0034); the threshold came out at 0.011,
  above the predicted 0.009-0.010; the control-row call fell on the side I leaned to. The 8 / 10 share
  (5.8%) is close to the 5.5% expected from independent folds, so the A/A shows little extra
  same-sign agreement from fold correlation in AUC. Ten of ten still happened by chance for FPR@TPR95.
- **Open, not changed here:** the EER guardrail limit (0.005) was set at about three times the old EER
  spread (0.0015). The new spread is 0.0036, so 0.005 is now about 1.4 spreads, and a true improvement
  could be vetoed by chance. Rule 4 of this amendment keeps it; changing it needs a new decision.
