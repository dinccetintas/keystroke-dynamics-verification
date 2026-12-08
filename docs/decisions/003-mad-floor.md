# 003 — Floor on the scaled Manhattan deviation

- **Date:** 2026-12-02
- **Status:** accepted (2026-12-02)
- **Phase:** protocol

## Question

The baseline divides each feature's distance by that feature's mean absolute deviation (MAD)
over the enrolment attempts. If a subject typed a feature identically in every enrolment attempt,
the MAD is 0 and the score is undefined. Decision 001 left the floor to be chosen on development
data. It has to be fixed before evaluation subjects are scored, because we cannot see whether it
triggers for them.

## Hypothesis and prediction (written before the experiment)

With 4-decimal timings and natural typing variability, a zero MAD should be rare at k = 200 and
possible but uncommon at k = 10. If zero MADs were frequent at k = 10, the floor would be a
modelling choice rather than a guard and would need its own experiment.

## Options considered

| Option | For | Against |
| --- | --- | --- |
| **A. 0.0002 s, the reference clock's stated accuracy** | Physical reason: deviations below the clock's accuracy cannot be told apart from measurement error. Not tuned on data | None found on development data (never triggers) |
| B. 0.0001 s, the recording resolution (4 decimals) | Also never triggers | Resolution is finer than the clock's accuracy, so it suggests a precision the data does not have |
| C. A percentile of the development MAD distribution (1st percentile, about 0.0034 s at k = 10) | Data-driven | Changes the score for real features, so it becomes a tuned model parameter that needs its own justification and experiment |

## Experiment

MAD of all 31 features for each of the 34 development subjects, template rows chosen exactly as
in the protocol (k = 200: sessions 1-4; k = 10: session 1, reps 1-10). Evaluation subjects were
not loaded (`load_cmu()` default). Smallest gap between distinct timing values in the file:
0.0001 s.

## Evidence

| | Zero MADs | Smallest MAD | 1st percentile | Median |
| --- | --- | --- | --- | --- |
| k = 10 | 0 of 1,054 | 0.00246 s (`H.five`) | 0.00344 s | 0.0356 s |
| k = 200 | 0 of 1,054 | 0.00330 s | 0.00472 s | 0.0339 s |

The prediction held: no zero MAD on development subjects, even at k = 10. The smallest MAD is about
12 times the clock's accuracy, so options A and B leave every development score unchanged.

## Contribution

Not applicable: the floor does not change any development score.

## Decision

Option A: `a_j = max(MAD_j, 0.0002 s)`. The floor is a guard, not a model parameter. The number of
(subject, feature) pairs where it triggers is counted at scoring time and reported in the README,
for development and, after the freeze, for evaluation.

What we give up: nothing measurable on development data. If an evaluation subject has a MAD below
0.0002 s, that feature dominates their score, and the reported count makes that visible.

## Risks and follow-ups

- Learned embeddings (Day 3 onward) that reuse a per-dimension scaled distance need their own floor
  in their own units; this value applies to raw timings in seconds only.

## Sources

- CMU Keystroke Dynamics Benchmark page, section 2: reference clock "accurate to within ±200
  microseconds". https://www.cs.cmu.edu/~keystroke/
- Killourhy & Maxion (2009), section 5.5: scaled Manhattan definition (no floor is described).
  http://www.cs.cmu.edu/~keystroke/KillourhyMaxion09.pdf
