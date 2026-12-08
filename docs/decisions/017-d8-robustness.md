# 017 — D8: robustness to missing and noisy timings

- **Date:** 2026-12-06
- **Status:** accepted (2026-12-06), before any D8 run, after one independent review. It carries out decision 008, item 5 and adds what decision 015 requires for E1.
- **Phase:** encoder

## Question

The brief (Part 2, "Robustness"): "Show how your verifier degrades when timings are missing or noisy (for example,
drop or perturb a fraction of the evaluation timings), and explain the result." Decision 015 carries E1, which has
no rule for a missing timing; decision 008, item 5 pre-registered a test of the GRU's missing-timing components.
This record fixes the perturbations, E1's missing-value rule and the baseline's, before any D8 number exists.


## Fixed for every arm

1. **Only test attempts are perturbed.** Templates are fitted on clean enrolment attempts (decision 008, item 5:
   "enrolment stays clean"). The development table is perturbed once per axis, level and draw
   (`keystroke.eval.perturb`), and every arm scores that same copy (`score_group(test_table=...)`), so all
   comparisons stay paired. Noise on test attempts only is a worst case: a real device's clock also touches
   enrolment.
2. **Three draws** (perturbation seeds 0, 1, 2) per level; each fold's metrics are averaged over the draws, so one
   lucky draw cannot decide a rule. **Common random numbers:** one draw per attempt is shared by every level of an
   axis (drop sets are nested as p grows; noise is the same draw times σ).
3. **Missing axis**, p ∈ {0, 0.1, 0.2, 0.3, 0.5} (decision 008, item 5), i.e. 0, 2, 4, 6 and 10 of the 19 non-Enter
   intervals per attempt (round(p × 19)).
   - The unit is a time interval: a key's hold or the flight between two keys. A dropped flight masks UD and DD. A
     dropped hold also masks the DD that contains it, since DD = H + UD would otherwise give it back to the
     baseline (found by the review). No model can recover a dropped interval from what is left (tested).
   - Enter's two intervals (seen only by the baseline) are each dropped with probability p.
   - Because of the masked DD, the baseline's share of missing columns is above p (61% at p = 0.5); the
     information lost is the same as the encoders'.
4. **Noise axis**, σ ∈ {0, 5, 10, 20, 40} ms on every event time; the 31 timings are recomputed from the events
   (exact: maximum rebuild error 5 × 10⁻¹⁵ s on CMU). Browser clocks have "expected precision on a regular computer
   [of] 10–15 ms" (Aalto data card). At σ = 40 ms, 7.8% of holds turn negative; encoders clip them to 0
   (decision 008, item 4), the baseline uses them as they are. It is a stress point, not a realistic clock.
5. **Quantise axis** (descriptive, added after the review): event times rounded to a clock grid g ∈ {8, 16} ms with
   a phase drawn per attempt, the noise actually seen in Aalto (3.3% of users on an 8 ms grid; decision 008,
   item 3). Axes are never combined.
6. **Scoring:** the primary scorer for encoders (decision 008, item 1), the baseline's own detector; pooled metrics,
   both k reported separately (decision 002, rule 5). MAP@R is not computed under perturbation.

## Missing-value rules

| Model | Rule | Status |
| --- | --- | --- |
| Baseline | Scaled Manhattan over the observed features only, × 31 / (number observed). Filling with the template's mean would add 0 distance, so a missing feature would make an attempt look more like its owner. | Fixed; an extension of the brief's definition, stated in the report |
| E1 (a) | Mean fill: a missing standardised input becomes 0 (the training mean), then WCCN | Candidate |
| E1 (b) | Conditional mean: from the training half's mean μ and covariance Σ of the clipped, standardised, clean inputs, xₘ = μₘ + Σₘₒ Σₒₒ⁻¹ (xₒ − μₒ), then WCCN. No setting to tune. | Candidate |
| GRU | Zero fill + indicator + training-time masking (decision 008, item 5) | Tested below as pre-registered |

**Stated so the curves are read correctly:** the baseline marginalises (it scores the observed features only) and E1
imputes, so a baseline-against-E1 curve mixes the model with its missing-value rule. E1's rule is chosen on the same
development curves it is then reported on, a mild optimism for E1 under missing timings.

## Decisions this record makes with the runs

1. **E1's rule: (b) replaces (a) only if (b) − (a) is real** under decision 002 (deterministic: threshold 0.011,
   at least 8 of 10 folds, guardrails EER and FNR@TNR99 averaged the same way). The metric is pooled AUC averaged
   over k, over the three draws and over **p ∈ {0.1, 0.2, 0.3, 0.5}**. p = 0 is left out because the two rules are
   identical there by construction; this deliberately differs from item 5's all-five-p metric. Otherwise (a), the
   simpler rule, is kept.
2. **Decision 008, item 5:** A0 (CMU only; 500 steps, lr 0.0003, P = 12, K = 4), 3 seeds (100-102) × 10 folds.
   - Arms: default; without the indicator (the GRU ignores the two indicator channels: 3 + 8 inputs); without
     training-time masking; and, completing the 2 × 2 after the review, **neither** (zero fill only, an option of
     item 5's table).
   - Metric: pooled AUC averaged over k, the three draws and all five p. Decision 007's seed rules; sd_seed is the
     larger of the two compared arms' standard deviations of **this same metric**; threshold max(0.011, 3 × sd_seed);
     guardrails (EER, FNR@TNR99) on the same averages.
   - A component stays only if removing it is really worse (default − without it is real). If both single removals
     are inconclusive, default − neither decides: real → both stay; otherwise the simplest arm (neither) wins.
     Guardrail of item 5: at p = 0 a kept component may not cost more than the threshold (reported).
   - **Known confound of "without masking":** CMU training windows have no missing timings, so with masking off the
     indicator channels are always 0 in training, their input weights never receive a gradient, and at test time they
     inject an untrained signal. The arm measures "no masking, untrained indicators"; the "neither" arm shows
     masking's effect without that confound.
   - The default arm is A0 re-run with seeds 100-102 and must reproduce A0's saved metrics at p = 0 exactly. The
     verdict describes the GRU in the ablation ladder; D7's arms are not re-run with a changed component (decision
     007).

## Reported, not decided (decision 015: D8 does not reopen the encoder choice)

- Curves over p, σ and g, per k, for the baseline, E1 (both rules on the missing axis), the four A0 arms and A3 (seeds
  100-102: fine-tuned again from the saved D7 pre-trainings; must reproduce D7's metrics at p = 0).
- At each level, each model's change from its own clean value: 10-fold mean difference and folds negative
  (deterministic models) or decision 007's seed summary (GRU arms). Bootstrap intervals are not computed for the
  curves (their number would be large); differences below the 0.011 floor are read as point estimates.

## Not run

- C − B at p > 0 (decision 016, reading 5): the GRU is not carried, and C's weights for seeds 103-104 were not kept.
- Perturbed enrolment; axes combined; hold drops against flight drops separately.

## Predictions (written before the run)

- **P33:** E1 (b) − (a) is real, and grows with p.
- **P34:** at p = 0.5, E1 with the chosen rule is still above the baseline (point estimate, mean over k). The
  baseline at p = 0.5 lies between 0.78 and 0.83 (clean 0.854).
- **Decision 008's item 5 prediction stands:** training-time masking really helps (large gain at p ≥ 0.2); the
  indicator is inconclusive once masking is present. Added: default − neither is real.
- **P35 (point estimates):** up to σ = 5 ms every model loses less than 0.005 AUC (mean over k). At σ = 20 ms E1
  loses more than the baseline: WCCN enlarges the directions where a person varies little, and noise enters them too
  . At σ = 20 ms A3 loses less than E1.
- **P36:** under missing timings A3 degrades more slowly than E1: E1 − A3 at p = 0.5 is smaller than at p = 0.
- **P37:** on the quantise axis every model loses less than 0.01 AUC at 16 ms (point estimates).
- **P38:** relative to its clean value, every model loses more at k = 10 than at k = 200 under missing timings.

## Compute

E1 and baseline curves: minutes (deterministic). GRU: 120 A0 fine-tunes (about 35 minutes) and 30 A3 fine-tunes
from the saved pre-trainings (about 20 minutes), each saved with its weights and per-level metrics as it finishes (`outputs/d8/`, not committed), so a restart
resumes. No evaluation subject is loaded.

## Result (`docs/experiments.md`, entry "d8"; filled 2026-12-07)

All clean results reproduced their references exactly (baseline and E1 against the logs; A0 default and A3, seeds
100-102, against the saved D7 runs). Realised missing shares at p = 0.5: 52.6% of encoder inputs, 60.9% of the
baseline's columns.

**Decision 1, E1's rule:** (b) − (a) **+0.0044**, 8/10 folds, below 0.011: **inconclusive. E1 keeps (a), mean
fill.** The gap grows with p (+0.0008, +0.0021, +0.0041, +0.0106 at p = 0.1, 0.2, 0.3, 0.5), so (b) matters only
when half the timings are gone.

**Decision 2, item 5 (A0):** all inconclusive. Default − no indicator −0.0013 (threshold 0.0147); default − no
masking +0.0068 (0.0150); default − neither −0.0034 (0.0166). By the rule, **the simplest arm wins: zero fill
only (neither).** The indicator and training-time masking did not earn their place. Masking trades clean accuracy
for robustness: at p = 0 the default arm is 0.0159 below "neither" (1/10 folds positive), the curves cross at
p = 0.3 (both 0.8087), and at p = 0.5 the default arm is 0.020 above. Item 5's guardrail does not apply (no
component kept).

Curves (pooled AUC, mean over k; change from the model's own clean value):

| Model | clean | p = 0.5 | σ = 5 ms | σ = 20 ms | σ = 40 ms | g = 16 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.8537 | −0.0311 | −0.0106 | −0.1095 | −0.2081 | −0.0096 |
| E1 (a), carried | 0.9022 | −0.0758 | −0.0055 | −0.0696 | −0.1605 | −0.0048 |
| E1 (b) | 0.9022 | −0.0652 | (as a) | (as a) | (as a) | (as a) |
| A0 default | 0.8408 | −0.0726 | −0.0046 | −0.0597 | −0.1377 | −0.0040 |
| A0 neither | 0.8567 | −0.1088 | −0.0063 | −0.0777 | −0.1636 | −0.0057 |
| A3 | 0.8927 | −0.0601 | −0.0068 | −0.0893 | −0.1996 | −0.0059 |

Every model is worse than clean in 10/10 folds (and 3/3 seeds) at every non-zero level.

**Reading.** E1 stays above the baseline at every level of every axis (point estimates; at p = 0.5 by only
+0.0038). It loses more than the baseline under missing timings (−0.076 against −0.031): the baseline scores the
observed features only, while E1's mean fill pulls a missing input to the population, away from the person.
Under noise it loses less than the baseline. A3 loses less than E1 under missing timings and overtakes it at
p = 0.5 (0.8326 against 0.8264, point estimate, not tested); under noise A3 loses more. Decision 015 named this
in advance as the report's limitation if E1 degraded "much faster" than A3: it does under heavy missingness only,
and the opposite holds under noise. The choice is not reopened (decision 015).

**Predictions:**
- **P33 failed:** the gap grows with p, but it is not real.
- **P34 held:** at p = 0.5 E1 (a) 0.8264 > baseline 0.8226; the baseline 0.8226 lies in [0.78, 0.83].
- **Item 5's prediction failed:** masking's gain is large only at p = 0.5 (+0.036 at p = 0.5, +0.003 at p = 0.2) and
  not real over the five p; default − neither is not real. The indicator part held (inconclusive with masking).
- **P35 failed in all three parts:** at σ = 5 ms the baseline (−0.0106), A3, no-masking and neither lose more than
  0.005; at σ = 20 ms E1 loses less than the baseline, and A3 loses more than E1. Wiki 14's argument (WCCN
  enlarges noise) did not predict the comparison; the baseline's per-person MAD scaling enlarges it too, and the
  baseline also reads DD, which carries two noisy events (an explanation, not tested).
- **P36 held:** E1 − A3 is +0.0095 clean and −0.0062 at p = 0.5.
- **P37 held:** at 16 ms every model loses less than 0.01 (the baseline 0.0096, barely).
- **P38 failed:** at p = 0.5 only the baseline and E1 (a) lose more at k = 10 than at k = 200; E1 (b), the four A0
  arms and A3 lose more at k = 200.

**Consequences.**
- The carried system is E1 with mean fill; the report shows its curves beside the baseline's and A3's, with the
  disclosures above (test-only perturbation; rule and model mixed; E1's rule chosen on these curves).
- The GRU's missing-timing components are reported as not earning their place on dev-CV. A0 and A3 were trained
  with masking, which cost 0.013 to 0.016 clean AUC on A0 (against no masking and neither) (point estimate, not tested on A3). D7's choice is not
  reopened; an A3 without masking, like WCCN on A3, would need its own record and decision.

## Review record

An independent reviewer read decisions 002, 006, 007, 008, 015, the brief and the first draft (and the
perturbation code). Changes: a dropped hold also masks its DD (blocking: the baseline could recover it); common random
numbers and three draws per level; the "neither" arm and the rule when both removals are inconclusive; the confound
of the no-masking arm stated; sd_seed and guardrails for item 5 fixed on the curve-averaged metric; the quantise
axis; realised drop counts; disclosures (rule and model mixed, E1's rule chosen on the reported curves, test-only
noise is a worst case); P37 and P38; point-estimate labels.

## Sources

- Brief, Part 2 ("Robustness"); decisions 002, 006 (NaN as the mask), 007 (seed rules), 008 (items 1, 4, 5), 015,
  016 (van Buuren, FIMD §1.3.3-1.3.4); Aalto and CMU data cards (clocks).
