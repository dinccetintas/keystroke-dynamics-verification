# 018 — The verifier ladder on E1: one-class, two-class and score normalisation

- **Date:** 2026-12-07
- **Status:** accepted (2026-12-07), before any Phase 3 run, after one independent review (record below).
  Carries out the Part 3 plan.
- **Phase:** verifier

## Question

Phase 2 fixed where an attempt lands (E1: WCCN on the 19 hold and flight timings, mean fill; decisions 015, 017).
Brief, Part 3: "build a verifier from their enrolment attempts that outputs a score... Pick one approach and justify
it; doing both is a bonus." Which verifier on E1 scores best on development CV, does a two-class verifier with a
fixed background of development subjects beat the best one-class verifier, and does score normalisation help?


## What is already known (disclosed)

E1's diagnostic panel (`docs/experiments.md`, entry "linear"), same folds, pooled AUC mean over k: cosine to the
enrolment centroid **0.9102**; scaled Manhattan on the embedding, a per-person scale with no shrinkage, **0.8468**;
the current scorer 0.9022. V1a below is therefore not a blind test, and P41 and P43 are written knowing these numbers.

## Fixed for every arm

1. **Protocol.** Development CV, the committed 10 folds (decision 001). E1 refitted per fold on the training half
   (`fit_e1`, mean fill); the validation half is scored with `score_group` and `evaluate.py`.
2. **Who may enter a cohort or a background:** training-half subjects only (decision 001; decision 015: development
   subjects, no external data). Every builder (cohort attempts, background, cohort enrolment) refuses a validation
   subject (`ValueError`, tested), and a test shows that changing every validation attempt leaves E1, the cohort
   and the background unchanged. Final system: the 34 development subjects.
3. **Which attempts** (all from training-half subjects; the two sets are disjoint):

   | Set | Attempts per training subject | Per fold | Final | Used by |
   | --- | --- | --- | --- | --- |
   | Cohort attempts | sessions 5-8, reps 1-10 (40) | 680 | 1,360 | Z-norm |
   | Cohort templates | the protocol's enrolment rows for the same k | 17 | 34 | T-norm |
   | Background | sessions 1-4, reps 1-10 (40) | 680 | 1,360 | V3 negatives |

   *Change from the plan (made before any run):* the plan let one set serve as both cohort and background. For V3
   that would compute Z-norm statistics on the model's own training negatives. The background therefore takes the
   same people's earlier sessions. Cohort attempts mirror how test impostors are drawn (sessions 5-8, reps 1-10;
   .

   **What this does not fix (stated before the run, found in review):** the split is by attempt, not by person.
   V3's Z-norm cohort is made of the same 17 people its background taught it to push down, and E1 itself was
   fitted on every session of those people. Their cohort scores are therefore expected to sit lower than unseen
   impostors' scores, for every arm a little (E1) and for V3 more, so μ_t is biased low and Z-normalised genuine
   scores are inflated. The bias is shared by all targets of a fold, so its effect on pooled AUC should be small;
   its effect on threshold transfer is not. It is not leakage (only training subjects are involved) and the final
   system has the same property. A person-disjoint split (half the training subjects as background, half as
   cohort) was considered and not run: it halves both sets.

   **T-norm with V3:** a cohort subject's own template is trained on 640 negatives (its own 40 rows removed), a
   target's on 680, so cohort templates are very slightly less sharp than targets'. Expected effect: negligible.
4. **Settings fixed now, never tuned:** 1-NN uses the single nearest point; shrinkage weight **n0 = 10**; logistic
   regression with L2 penalty, **C = 1**, balanced class weights, solver lbfgs (deterministic). Tuning on the inner
   split (decisions 007, 010) was considered and not chosen (5 inner-validation subjects; two settings with a plain
   meaning are easier to defend). Not tuning is a risk for V3: a poor C would make two-class look worse than it is.
5. **Seeds.** Every arm is deterministic; decision 007's seed rules do not apply.
6. **Rule.** Decision 002 as amended: a candidate is really better than a reference if the 10-fold mean of pooled
   AUC (mean over k) exceeds the reference by more than **0.011**, positive in **at least 8 of 10** folds, and the
   guardrails hold (EER worse by at most 0.005, FNR@TNR99 by at most 0.02). Rule 5: both k reported.

   **Near the threshold** (decision 002: "If a later comparison lands close to [the threshold], the A/A test is
   rerun with more pairs before the call"). If a deciding comparison's difference lies within ±0.002 of 0.011
   (0.009 to 0.013), the run stops before that call (`BorderlineError`, tested). Decision 002's A/A test is then run
   on the comparison's **reference arm**: E1 with that verifier, enrolment rows resampled with replacement under
   two seeds (`keystroke.eval.aa.resampled_fit`), **200 pairs, no bootstrap**, the same 10 folds. Its threshold, 3
   × the standard deviation of the 10-fold mean difference rounded up to 0.001, replaces 0.011 **for that
   comparison only**; the fold-sign rule and the guardrails are unchanged. It is stored in
   `outputs/p3/aa_thresholds.json` and logged, and the run resumes from saved scores.
7. **Champion rule.** V0 is the incumbent. Candidates are tried in the order of the table below; one replaces the
   incumbent only if it is really better than the incumbent. Ties keep the incumbent, whichever is simpler.
8. **Reported for every arm:** against the baseline, V0, its parent and the incumbent at the time: difference
   (mean over k and per k), folds positive, verdict, guardrail changes (mean over k and per k), and the mean
   per-fold paired subject-bootstrap 95% interval (1,000 replicates, decision 001), per k. Per-subject mean AUC is
   reported for every arm. V0 must reproduce entry "linear" before any call (PV0, enforced).
9. **Saved outputs** are keyed by arm and fold and carry a settings manifest; a rerun refuses saved scores made
   under other settings.

## The arms (E1 embedding e; unit vectors written ê; enrolment e_1..e_k; c their mean)

| Arm | Score (higher = more likely genuine) | Changes from parent | Parent |
| --- | --- | --- | --- |
| **V0** | −mean_i ‖ê − ê_i‖ | current scorer (decision 008, item 1) | — |
| **V1a** | cos(ê, unit(mean_i ê_i)) | one averaged point instead of all points | V0 |
| **V1b** | −min_i ‖ê − ê_i‖ | nearest point instead of the mean over points | V0 |
| **V2a** | −‖e − c‖ | no unit-length step: Mahalanobis distance with the population's within-person covariance (identity in E1 space) | V1a |
| **V2b** | −‖(e − c) / σ‖, σ_j² = (k·s_j² + n0·1) / (k + n0), s_j² the enrolment's (biased) variance in dimension j | the person's own spread, shrunk toward the population's (1) | V2a |
| **V2c** | V2b with n0 = 0 | no shrinkage; diagnostic for H3, never selected | V2b |
| **V3** | logistic regression on e: enrolment (label 1) against the background (label 0); score = decision function (log-odds) | learns a boundary against other people | one-class winner O |

Variances use the biased estimate (divide by k), the same convention as WCCN's within-class covariance, so the
population average of s_j² on training subjects is 1. A floor of 10⁻⁶ guards σ_j² at n0 = 0.

**Stages.** A: V1a, V1b, V2a, V2b in that order against the incumbent → one-class winner **O**. B: V3 against O
→ the stage-B winner. C: normalisation on the stage-B winner. The loser of stage B is also normalised with the same
method, reported, never selected.

## Normalisation (stage C)

Raw score s of test attempt x against template t:
- **Z:** (s − μ_t) / σ_t, with μ_t, σ_t from t's scores of the cohort attempts.
- **T:** (s − μ_x) / σ_x, with μ_x, σ_x from x's scores against the cohort templates of the same k.
- **S:** (Z + T) / 2.

Each of Z, T and S is compared with none. The simplest real one wins (order Z, T, S); a more complex one replaces it
only if it is really better than it. Adaptive (top-N) S-norm is not run.

## Hypotheses and predictions (written before any run)

- **H3 (k = 10 is the main story; population information helps most there).**
  - **P41:** V2c loses to V2b by more than 0.03 pooled AUC at k = 10, and by less than 0.01 at k = 200.
  - **P42:** V2b − V2a is inconclusive; point estimate within ±0.005 at k = 10 and positive at k = 200.
- **V1, V2a.**
  - **P43:** V1a − V0 reproduces the panel (+0.0080, mean over k) and is inconclusive.
  - **P44:** V1b − V0 is negative at k = 10 and within ±0.005 at k = 200.
  - **P45:** V2a − V1a is inconclusive with a negative point estimate (an attempt's length carries more of a slow or
    fast day than of identity).
  - **P-O:** the one-class winner O is V0.
- **H5 (one-class against two-class).**
  - **P46:** V3 − O is inconclusive; point estimate negative at k = 10 and positive at k = 200.
- **H4 (normalisation helps pooled more than per-subject).**
  - **P47:** Z-norm leaves per-subject AUC unchanged (tested; any change is a bug).
  - **P48:** Z-norm's pooled AUC gain is larger at k = 10 than at k = 200, and FNR@TNR99 improves by more than 0.02
    at both k.
  - **P49:** T-norm is below Z-norm (point estimate): 17 cohort templates per fold are few for a per-attempt mean and
    spread. S lies between Z and T.
- **PV0 (check, not a prediction):** V0 reproduces entry "linear" exactly (k = 10 0.8607, k = 200 0.9436).

## Compute

Closed form throughout. Per fold, E1 fits in under a second; logistic regression fits 17 × 2 models of 19
dimensions on about 690 rows, plus 17 × 2 cohort models for T-norm. Expected: a few minutes for all arms. Per fold
and arm, metrics, scores and fitted parameters are saved under `outputs/p3/` (not committed); a rerun skips what
exists.

## Review record

One independent reviewer read the brief, decisions 001, 002, 008, 015, 017, this record (draft) and the code, before
any run; no results existed. Leakage: clean (traced through E1, cohort, cohort templates, background, impostors).
Changes made:
- **Blocking:** the near-threshold A/A rule was in decision 002 but neither defined here nor in the code; item 6
  now defines it and the code stops on a borderline call.
- Parent comparisons now carry verdicts; per-k guardrail changes are logged (P48).
- PV0 enforced, not just printed.
- The cohort-enrolment builder now refuses validation subjects itself (tested).
- Item 3 states what the session split does not fix (person overlap) and the T-norm 640 / 680 asymmetry.
- The champion and normalisation rules, the borderline stop and V3's per-subject background exclusion moved into
  `keystroke.verify.ladder` and are tested on synthetic tables; an end-to-end context test shows validation data
  cannot change E1, the cohort or the background.
- The interval script reads the references the ladder actually used; saved scores carry a settings manifest.
- Logistic regression: solver and `l1_ratio` explicit; an unconverged fit raises; intercept tested. T-norm
  templates are built only when needed.

## Result

Run 2026-12-07 (`docs/experiments.md`, entries "p3-aa" and "p3-ladder"; commit `39c5c48` plus the one-line report
fix committed in `bafbfff`, which changes no score or decision). Development subjects only. The choice below is the
pre-registered rule's output, applied as written.

**Choice: V1b (nearest enrolment point, unit vectors) on E1, no score normalisation.**

| Arm | pooled AUC k = 10 | k = 200 | mean over k |
| --- | --- | --- | --- |
| baseline | 0.7924 | 0.9150 | 0.8537 |
| V0 | 0.8607 | 0.9436 | 0.9022 |
| V1a | 0.8645 | 0.9559 | 0.9102 |
| **V1b** | **0.8603** | **0.9664** | **0.9133** |
| V2a / V2b / V2c | 0.7143 / 0.8008 / 0.7728 | 0.8590 / 0.9015 / 0.8981 | 0.7867 / 0.8511 / 0.8355 |
| V3 | 0.8673 | 0.9534 | 0.9104 |
| V1b + Z / T / S | 0.8572 / 0.8747 / 0.8733 | 0.9609 / 0.9660 / 0.9683 | 0.9090 / 0.9204 / 0.9208 |
| V3 + Z / T / S | 0.8713 / 0.8811 / 0.8878 | 0.9428 / 0.9586 / 0.9573 | 0.9071 / 0.9198 / 0.9226 |

The deciding steps:

1. **V1a − V0 = +0.0081**, 10/10 folds, inconclusive (threshold 0.011): V0 stays.
2. **V1b − V0 = +0.0112**, 9/10 folds: within 0.002 of 0.011, so the run stopped (item 6). The A/A on V0 (200
   pairs, resampled enrolment, 10 folds) gave sd 0.0021, threshold **0.007** for this comparison only. With it the
   step is **real**; guardrails improve on the mean over k (EER −0.017, FNR@TNR99 −0.080). V1b becomes champion.
3. V2a − V1b = −0.127 and V2b − V1b = −0.062, 0/10 folds: V1b stays. O = V1b.
4. **Stage B: V3 − V1b = −0.0030**, 4/10 folds, inconclusive: W = V1b, L = V3.
5. **Stage C on V1b:** Z −0.0043 (2/10), T +0.0070 (10/10), S +0.0075 (10/10), all below 0.011: none is real, so
   the simplest mode, none, stays.

What the choice hides, stated plainly:

- **V1b's gain is all at k = 200** (+0.0227); at k = 10 it equals V0 (−0.0004), and its FNR@TNR99 at k = 10 is
  0.022 worse. The guardrail is checked on the mean over k (decision 002), where it improves; per k, the k = 10
  change is just past the 0.02 limit. With 10 enrolment attempts a nearest neighbour has little to choose from;
  with 200 it finds the attempt typed on a similar day.
- **The step was won on a threshold lowered by the A/A rule** (0.007 instead of 0.011). The rule was fixed before
  any run, and V1b − V0 also passes 9/10 folds; the A/A measures enrolment-resampling noise, not fold noise.
- **S-norm is consistent but small:** +0.0075 on V1b in 10/10 folds, +0.0122 (real) on V3. Against V0, V1b + S is
  real (+0.0187, 10/10 folds), but the rule compares a mode with its own arm, and the gain does not clear it.
- **V3's pooled AUC is close to V1b's but its tail is poor:** FNR@TNR99 0.90 at k = 10 and 0.71 at k = 200 (V1b
  0.77 and 0.41). A linear boundary against the 17 training-half background people is not tight at the
  high-security end.

Prediction check:

| Prediction | Observed | Held? |
| --- | --- | --- |
| PV0 (check): V0 = 0.8607 / 0.9436 | 0.8607 / 0.9436 | yes |
| P41: V2c − V2b below −0.03 at k = 10, above −0.01 at k = 200 | −0.0279; −0.0034 | no at k = 10 (narrowly); yes at k = 200 |
| P42: V2b − V2a inconclusive; ±0.005 at k = 10, positive at k = 200 | +0.0645 **real**; +0.0865; +0.0425 | no: shrinkage toward 1 helps a lot, most at k = 10 |
| P43: V1a − V0 ≈ +0.0080, inconclusive | +0.0081, inconclusive | yes |
| P44: V1b − V0 negative at k = 10, within ±0.005 at k = 200 | −0.0004; +0.0227 | k = 10 only as a sign (it is zero); no at k = 200 |
| P45: V2a − V1a inconclusive, negative | −0.1236, 0/10 folds | yes, far larger than expected |
| P-O: O = V0 | O = V1b | no |
| P46: V3 − O inconclusive; negative at k = 10, positive at k = 200 | −0.0030 inconclusive; +0.0071; −0.0130 | verdict yes; both signs reversed |
| P47: Z-norm leaves per-subject AUC unchanged | V1b 0.8589 / 0.9635 and V3 0.8730 / 0.9449, unchanged | yes |
| P48: Z gain larger at k = 10; FNR@TNR99 better by > 0.02 at both k | Z lowers AUC at both k (−0.0031, −0.0055); FNR@TNR99 worse (+0.017, +0.036) | no |
| P49: T below Z; S between | T and S above Z; S highest | no |

What the misses suggest (readings, not tested): (a) the unit-length step carries most of E1's verifier gain
(P45: dropping it costs 0.12), consistent with an attempt's overall speed being more a day's state than a person's
identity; (b) a per-person spread helps once shrunk toward the prior of 1 (V2b − V2a +0.0645, real), and the
unshrunk spread is worse than the shrunk one, mostly at k = 10 (V2c − V2b −0.028 at k = 10, −0.003 at k = 200), as
shrinkage theory says; P42 underestimated how far people's spreads in E1's space are from 1, even after WCCN;
(c) Z-norm, which rescales a template's scores, lowers pooled AUC, while T- and S-norm, which rescale an
attempt's, raise it in 10/10 folds but below the threshold (P48, P49).

Paired subject-block bootstrap intervals for every comparison: `docs/experiments.md`, entry "p3-intervals" (its
`-dirty` tag is an uncommitted working note; no code differed). They agree with the calls: V1b − V0 lies wholly
above 0 in 10/10 folds at k = 200 (mean interval [+0.011, +0.033]) and straddles 0 at k = 10; V1b − baseline lies
above 0 in 9/10 folds at k = 10 and 10/10 at k = 200; V1b + S − V1b lies above 0 in 7/10 folds at k = 10 only.

## Sources

- Brief, Part 3 and "Rules"; decisions 001, 002, 007, 008 (item 1 and its correction), 015, 017.
- `docs/experiments.md`, entry "linear" (panel).
- Sources for Z/T/S-norm, the 1-NN detector, the shrinkage form and the logistic regression settings: the original papers.
