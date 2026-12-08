# 001 — Evaluation protocol, development cross-validation and pre-registered predictions

- **Date:** 2026-12-02
- **Status:** accepted (2026-12-02); section 3 deferred to decision 002
- **Phase:** protocol

## Question

Before any model exists, fix (1) how we read the brief's protocol, (2) how models will be compared
without touching evaluation subjects, and (3) what we expect the baseline to do, so that later
results cannot quietly reshape the measuring instrument.

## 1. Protocol as we read it

**Subject split.** Subject IDs sorted ascending as strings and numbered from 0; positions with
`position % 3 == 2` are evaluation subjects. Verified against the published CSV (51 subjects, IDs
zero-padded, so string order equals numeric order):

- Evaluation (17): `s004 s008 s012 s016 s019 s022 s026 s029 s032 s035 s038 s041 s044 s048 s051 s054 s057`
- Development (34): the remaining IDs.

**Scoring one subject** (`enroll_k` is the number of enrolment attempts in the template):

| Set | Rows | Label |
| --- | --- | --- |
| Template, k = 200 | Own sessions 1-4, reps 1-50 | — |
| Template, k = 10 | Own session 1, reps 1-10 | — |
| Genuine test | Own sessions 5-8, reps 1-50 (200) | 1 |
| Impostor test | Each of the other 16 evaluation subjects, sessions 5-8, reps 1-10 (16 × 40 = 640) | 0 |

840 rows per subject and `enroll_k`; 17 × 840 × 2 = 28,560 rows in `scores.csv`. The test set is
identical for both values of `enroll_k`; only the template changes.

**Interpretations where the brief leaves room:**

- *Scaled Manhattan:* "mean absolute deviation" is taken around the enrolment mean,
  `mad_j = mean_i |x_ij − mean_j|`, and the score is `−Σ_j |x_j − mean_j| / mad_j`. A floor for
  `mad_j = 0` (possible at k = 10) is chosen on development data and disclosed.
- *Evaluation-subject data:* a subject's own enrolment rows build only that subject's template.
  Nothing else about evaluation subjects enters training, tuning, normalisation, thresholds,
  exploratory analysis or parser rules. This holds per subject, not per row: other evaluation
  subjects' sessions 1-4 are as forbidden as their sessions 5-8.
- *Lockbox:* no number is computed on evaluation subjects, the baseline included, until a freeze
  record is committed. The CMU loader returns development subjects unless that record exists.

## 2. Development cross-validation

Model choices need a rehearsal of the evaluation inside the 34 development subjects. Whatever plays
the role of the evaluation subjects must also follow their rules: its subjects are the only
impostors, and they never enter training, cohorts or statistics.

| Option | Training identities | Impostors per validation subject | Estimates | Verdict |
| --- | --- | --- | --- | --- |
| **A. Repeated two-fold, 17/17 halves, 5 repetitions** | 17 | 16 × 40 = 640, exactly as in evaluation | 10 | Proposed |
| B. Five-fold (about 7 validation subjects) | 27 | 6 × 40 = 240 | 5 (or more with repeats) | Closer to the final 34 identities, but a 1% FPR rests on about 2 attempts per subject and pooled metrics are not comparable to evaluation |
| C. Leave one subject out | 33 | None available: the other 33 subjects are training identities, and using them as impostors leaks | — | Not valid under the protocol |

**Proposal: A.** Each validation half is a full mirror of the evaluation: 17 subjects, 840 rows each,
28,560 rows, scorable with `evaluate.py` unchanged. The cost is that encoders train on 17 identities
while the final encoder trains on 34, so cross-validation is pessimistic for learned encoders. That
gap is measured, not assumed, with an identity-count curve (training on 8, 12 and 17 identities
inside a half) on Day 4.

**Rules that go with it:**

- Splits are seeded and stored, so every experiment sees the same ten halves.
- Pooled metrics are computed within each validation half and then averaged; scores from different
  halves are never pooled, because each half has its own encoder and score scale.
- Normalisation cohorts, two-class backgrounds and feature statistics come from the training half
  (plus external data where used), never from the validation half.
- External (Part 1) data never changes this scheme. It may serve as training identities and as
  cohort or background, always on the training side of a half; the rehearsal and the final
  evaluation stay on CMU subjects under the brief's protocol. "Without Part 1 data" means no external
  data in any role. If external data helps, it also shrinks the main cost of option A (only 17 CMU
  training identities).

## 3. Selection metric — pending

Candidate primary metric: pooled AUC on development cross-validation, averaged over
`enroll_k ∈ {10, 200}`, with FPR@TPR95 and FNR@TNR99 as guardrails. It is **not fixed here**: the
baseline's spread across the ten halves and a same-versus-same (A/A) comparison are measured first,
and decision 002 then fixes the primary metric and the smallest difference we call real. No model
comparison is made before decision 002.

## 4. Pre-registered predictions (checked on Day 1, part B)

| ID | Prediction | Basis | If wrong |
| --- | --- | --- | --- |
| P1 | Killourhy & Maxion protocol on the 34 development subjects: scaled Manhattan mean per-subject EER in **[0.06, 0.13]** | Published 0.0962 (sd 0.0694 across 51 subjects); standard error of a 34-subject mean ≈ 0.0694 / √34 ≈ 0.012; band = ±3 standard errors | Look for the bug in the detector or data handling first; the band is not widened afterwards |
| P2 | Same check: ranking scaled Manhattan < Mahalanobis < Manhattan < Euclidean | Published 0.0962 < 0.1101 < 0.1529 < 0.1706 | A swap of the two closest detectors is tolerable; a scaled Manhattan that is not best suggests a bug |
| P3 | Our protocol: per-subject mean EER at k = 200 is **higher** than in the published protocol | Published impostors are the first 5 attempts of session 1 (unpractised); ours come from sessions 5-8, after each impostor has typed the password 200 times | Our assumption that practice makes impostors harder is wrong; record it |
| P4 | k = 10 is worse than k = 200 on every pooled metric | Ten attempts from one session estimate the spread of each feature poorly | Record it; it would undercut hypothesis H3 in the plan |
| P5 | Pooled AUC is lower than the per-subject mean AUC, for both k | Templates produce scores on different scales; one global threshold suits none of them perfectly | Score normalisation would matter less than expected |

The Killourhy & Maxion protocol, used only for P1 and P2, as stated on the benchmark page:
template from the subject's first 200 attempts, genuine test on the last 200, impostor test on the
first 5 attempts of every other subject; EER per subject, then mean and standard deviation. On the
development subjects this gives 33 impostors per subject instead of 50.

The published evaluation script interpolates the EER between ROC points, while the brief's scorer
takes the nearest ROC point; P1 uses interpolation to match the publication and reports both.

## Evidence

Recorded on 2026-12-02 (Day 1, part B). Development subjects only; evaluation subjects were not
loaded. The A/A spread follows with decision 002.

**Killourhy & Maxion protocol on the 34 development subjects** (`scripts/km_check.py`, commit
`1f6c18e`; 33 impostors per subject). Mean per-subject EER (sd):

| Detector | Interpolated EER (R script) | Nearest-point EER (brief's scorer) | Published, 51 subjects |
| --- | --- | --- | --- |
| Scaled Manhattan | 0.0912 (0.0707) | 0.0911 (0.0714) | 0.0962 (0.0694) |
| Mahalanobis | 0.1092 (0.0698) | 0.1106 (0.0693) | 0.1101 (0.0645) |
| Manhattan | 0.1495 (0.1022) | 0.1489 (0.1020) | 0.1529 (0.0925) |
| Euclidean | 0.1694 (0.1004) | 0.1696 (0.1011) | 0.1706 (0.0952) |

**Baseline on development cross-validation** (`make dev-baseline`, commit `21047e5`; full table in
`docs/experiments.md`). Means over the 10 folds (sd across folds):

| enroll_k | View | AUC | FPR@TPR95 | FNR@TNR99 | EER |
| --- | --- | --- | --- | --- | --- |
| 10 | pooled | 0.7924 (0.0201) | 0.6106 | 0.9653 | 0.2831 |
| 10 | per-subject mean | 0.8040 (0.0187) | 0.4393 | 0.7139 | 0.2324 |
| 200 | pooled | 0.9150 (0.0125) | 0.3950 | 0.7105 | 0.1564 |
| 200 | per-subject mean | 0.9106 (0.0123) | 0.3487 | 0.4823 | 0.1415 |

**Outcomes:**

| ID | Outcome | Detail |
| --- | --- | --- |
| P1 | **Held** | 0.0912, inside [0.06, 0.13]; 0.4 standard errors below 0.0962 (standard error of a 34-subject mean ≈ 0.0694 / √34 ≈ 0.012) |
| P2 | **Held** | Same order as published: scaled Manhattan < Mahalanobis < Manhattan < Euclidean |
| P3 | **Held, cause not isolated** | Per-subject mean EER at k = 200 is 0.1415 in our protocol against 0.0911 under Killourhy & Maxion on the same 34 subjects (both nearest-point). Two things differ between the protocols: impostor attempts (sessions 5-8 reps 1-10 against session 1 reps 1-5) and impostor pool (16 against 33 subjects). The prediction's reason, impostor practice, is the likelier cause but was not tested on its own |
| P4 | **Held** | k = 10 is worse on all four pooled metrics, by 0.12 AUC |
| P5 | **Held at k = 10, failed at k = 200** | Pooled AUC is below the per-subject mean at k = 10 (0.7924 against 0.8040; 8 of 10 folds) but slightly above it at k = 200 (0.9150 against 0.9106; 7 of 10 folds). On the three threshold metrics pooled is worse at both sizes (k = 200: FNR@TNR99 0.7105 against 0.4823), so the cost of one global threshold shows at operating points rather than in AUC |

Side finding: the timings satisfy `UD.a.b = DD.a.b − H.a` exactly (largest deviation 8.9e-16 s over
all development rows), so only 21 of the 31 features are linearly independent.

## Decision

Accepted on 2026-12-02:

- The protocol reading in section 1.
- Option A for development cross-validation: repeated two-fold, 17/17 halves, 5 repetitions,
  seeded and stored splits, pooled metrics computed within each half.
- Predictions P1-P5 as written, including the [0.06, 0.13] band for P1. The band is not widened
  after the result is seen.

Deferred: the primary selection metric and the smallest difference treated as real (decision 002,
after the baseline's noise has been measured).

What we give up: cross-validation trains encoders on 17 CMU identities instead of 34, so it is
pessimistic for learned encoders. The gap is measured with an identity-count curve on Day 4.

## Sources

- Brief, "Data", "Part 3", "Part 4" and "Rules".
- CMU Keystroke Dynamics Benchmark page, sections 2-4 and question Q3-1:
  https://www.cs.cmu.edu/~keystroke/ (protocol, published error rates and CSV checksum).

## Note (2026-12-04): the label is confounded with the position inside a session

Found by the shuffled-identity canary of the encoder pipeline (plan step D3). Impostor rows are reps 1-10
of each test session; genuine rows are reps 1-50. With validation identities shuffled, so that no scorer
can know who typed what, the no-learning control row still gave pooled AUC 0.439-0.492 (3 folds, both k),
below chance; restricting genuine rows to reps 1-10 brought it to 0.495-0.508. The first reps of a session
resemble each other (warming up) and resemble the enrolment of k = 10 (session 1, reps 1-10), so impostor
attempts look slightly more like the template than late genuine attempts do. The brief fixes the protocol,
so nothing changes; the effect lowers every verifier's pooled AUC and is stated in the report.
