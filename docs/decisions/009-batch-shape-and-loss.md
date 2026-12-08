# 009 — Batch shape (P × K) and the loss that uses it

- **Date:** 2026-12-04 (revised the same day after an independent review)
- **Status:** accepted (2026-12-04), before any run
- **Phase:** encoder

## Question

The loss trains on batches of P persons × K windows. Decision 007's tuning grid covers only learning
rate × steps, so P and K must be fixed before any encoder run. The literature gives a principle, not
our answer:

- Snell et al. (arXiv 1703.05175, §2.6): "it is usually best to train and test with the same “shot”
  number", and "it can be extremely beneficial to train with a higher N_c, or “way”, than will be
  used at test-time".
- Chung et al. (arXiv 2003.11982, Table 2, §3.4): with the prototypical loss, M = 2 utterances per
  speaker gave the lowest EER (2.32%) and M = 5 the highest (3.21%, Fast ResNet-34); the networks
  "perform best when the value of M matches the test scenario". Their test score is itself a mean of
  10 × 10 crop similarities.
- Hermans et al. (arXiv 1703.07737, §3.3) use K = 4 with P = 18 or 32; GPU memory is their stated
  reason for the batch size of 72, not for K. Musgrave et al. (arXiv 2003.08505, §3.1) use 8 classes ×
  4 with no stated reason. Keystroke work uses the largest K the data allow (Type2Branch, arXiv
  2405.01088: K = 15 because "no subject has fewer than 15 samples").

A hypothesis about what "matching the shot" means for our scorer was proposed and withdrawn: the
review showed that the primary scorer ranks a subject's attempts exactly as centroid cosine does
(finding 1 below; decision 008, correction under item 1). The author chose to test only the value of K.

## Prediction (written before the experiment)

- **P15:** no K is really better than K = 4 under the decision 002 rule, so K = 4 is kept. Point
  estimates: K = 2 highest and K = 11 lowest (Chung et al.'s ordering), all within the threshold.
- The prediction fails if K = 2 or K = 11 passes the rule against K = 4.

## Options considered

| Option | For | Against |
| --- | --- | --- |
| **Test K ∈ {2, 4, 11} on A0 before the decision 007 runs (chosen by the author)** | K is fixed by CMU evidence before the external arms | Departs from decision 007's "tuning fold only" for this one choice; costs runs |
| Fix K = 4 now, test after the gate | Follows decision 007 to the letter | A better K found later would not reach the main result |
| Fix K = 2 now | Chung et al.'s evidence | One speaker-verification table decides a setting the whole phase depends on |

## Loss: angular prototypical (user's choice, 2026-12-04; amends decision 008, item 8)

Chung et al. (§2.2): from each person in the batch, one window is the query and the other K − 1 form
the support; every person's prototype is the mean of its K − 1 support windows, so all prototypes are
built alike. The logit for a query and a prototype is w · cos(query, prototype) + b, with w > 0 and b
learned; softmax cross-entropy over the P persons. At K = 2 the support is one window. This replaces the
mix in the first draft (own prototype from K − 1, others from K, squared Euclidean, no scale), which
made negatives look closer by geometry alone (finding 2). Cosine matches the scorers, which work on
L2-normalised embeddings; Snell et al.'s Euclidean advantage was for unnormalised embeddings
(finding 3). No margin to tune; the initial w and b are stated in the code and the experiment log.

## Batch size: P = 128 / K (user's choice, 2026-12-04)

A training step of the GRU (2 × 64, 10 steps, forward and backward, 4 threads) costs about 17 ms for
48 and for 128 windows, 26 ms for 256, 44 ms for 640. Up to 128 windows the batch is free, and Snell et
al. (higher way) and Chung et al. (§3.4, "a bigger batch size has a positive effect", harder negatives)
favour more persons per batch.

- **External pre-training:** P = 128 / K, rounded down (K = 2 → 64, K = 4 → 32, K = 11 → 11).
- **CA-159:** at most 5 sessions per person; K ≤ 3 keeps all 124 train persons, K = 4-5 keeps 122,
  K ≥ 6 keeps none. CA-159 batches use K_CA = min(K, 3) and P = 128 / K_CA.
- **CMU (A0 and fine-tuning):** P = 12 always, the number of training subjects in the inner tuning split
  (decision 007). In the inner split every batch therefore holds all 12 subjects; in the full folds 12 of
  17 are drawn per batch. A CMU batch holds 24, 48 or 132 windows for K = 2, 4, 11.
- **Untested:** this experiment chooses K at P = 12. The pre-training trade-off (K = 11 cuts P from 32 to
  11) is not tested; it inherits the CMU choice.

## Experiment (D5b)

- **Arms:** A0 (CMU only) with K = 2, 4, 11; P = 12; everything else as decision 008 and the loss above.
- **One configuration, equal windows (user's choice):** the learning rate and step count are chosen once,
  for K = 4, on the inner split of the tuning fold (step D5). Every K uses that learning rate, with steps
  scaled by 4 / K so that every arm sees the same number of windows (K = 2: 2× steps; K = 11: 0.36×).
  Only K changes. The default K = 4 gets its own tuned configuration: a small advantage, in the direction
  of keeping the default.
- **Seeds:** 5 per K, paired by index across arms (seed s of every K shares its initialisation seed).
- **Evaluation:** all 10 development folds, primary scorer. The diagnostic panel is computed as always.
  Evaluation subjects are never used.
- **Order:** D3 (pipeline) → D5 (cost and the K = 4 configuration on the inner split) → D6 pilot, which may
  change the step count → **D5b, with the step count frozen** → decision 007 runs. D5b's runs are never
  reused: decision 007's A0 is trained again with the chosen K and fresh seeds, so its reported number is
  not the one that won a selection.
- **Time cap:** D5b has its own cap of 2 hours of wall-clock training, outside decision 007's 6 hours. If
  D5's timing puts 150 fine-tunes above it, seeds drop to 3 per K (90), and the author is told before the run.

## Decision rule (fixed now)

1. **Default K = 4.** K = 2 or K = 11 replaces it only if it is really better than K = 4 under decision
   002 and decision 007's seed rules: the seed-averaged 10-fold mean difference exceeds
   `max(0.011, 3 × sd_seed)`, where sd_seed is the largest of the three arms' seed standard deviations of
   the 10-fold mean primary metric; the seed-averaged per-fold difference is positive in at least 8 of 10
   folds; the difference is positive for every seed pairing; the guardrails hold.
2. If both challengers pass, the one with the larger mean difference wins. This ranks them by point
   estimates, not by a test between them; it is stated, not hidden.
3. **External arms** use the chosen K (CA-159 capped at 3) and P = 128 / K.

Known biases of this rule, all towards K = 4: two challengers at one threshold roughly double the chance
of a false switch, but the 3-standard-deviation threshold keeps it small; the EER guardrail sits at about
1.4 times its chance spread (decision 002, amendment 1, open), so chance can veto a challenger; K = 4 has
its own tuned configuration.

## Departure from decision 007

Decision 007 makes every pipeline choice on the CMU-only arm on the tuning fold. K is chosen on the
CMU-only arm on **all 10 folds**, because the tuning fold's inner validation has 5 subjects, too few to
separate K values. Effect, **in expectation**: if K wins by luck on these folds, a CMU-only model with
that K looks better on them, which makes A3 − A0 harder to pass. The protection is partial: A3 fine-tunes
with the same K on the same folds, so fold-specific luck is shared and partly cancels in A3 − A0.
Retraining A0 with fresh seeds removes the seed-level part of the selection, not the fold-level part.

## Risks and follow-ups

- On CMU, K and the batch size move together (24 to 132 windows); equal windows seen removes the
  "more data" difference, not the "bigger batch, more negatives per step" difference.
- With 12 persons per batch, A0 has few negatives whatever K is. An effect of K may show only in
  pre-training; that is not tested here (see "Untested").
- The finding that the primary scorer equals centroid cosine up to a per-subject factor is reported in
  Phase 2 regardless of this experiment.

## Handling of the review

| Finding | Handling |
| --- | --- |
| 1 (blocking) | Hypothesis withdrawn (user's choice); finding recorded in decision 008 and kept for the report |
| 2, 3 | Angular prototypical loss with symmetric prototypes, cosine, learned scale and bias |
| 4 | D5b after the pilot with frozen steps; its runs are never reused; A0 retrained with fresh seeds |
| 5 | One configuration (tuned at K = 4), steps scaled by 4 / K for equal windows seen |
| 6, 7 | Interaction removed with the hypothesis; one prediction with a stated failure condition |
| 8 | "In expectation", shared fold luck and the untested pre-training batch shape are stated |
| 9 | sd_seed defined, seed pairing and decision 007's per-seed rule included, biases listed |
| 10 | Inner-split versus full-fold batch difference stated |
| 11 | Attributions corrected here and in  |
| 12 | D5b's own 2-hour cap and the seed fallback |

## Independent review (2026-12-04, before acceptance)

A reviewer who saw only the records and the code returned 12 findings. The record
will be revised before acceptance; the revision says how each was handled.

1. **Blocking, verified.** For unit vectors, mean_i ‖x − e_i‖² = 2 − 2 ‖ē‖ cos(x, ē). The primary scorer
   (unsquared, but nearly the same) therefore ranks one subject's attempts exactly as cosine to the
   enrolment centroid does; the two differ only through ‖ē‖, a per-subject tightness factor that matters
   for pooled scores. Our own check (d = 64, k = 10 and 200, three spreads): within-subject Spearman
   correlation with centroid cosine 0.9998-1.0000; with the nearest enrolment attempt 0.76-0.99. H-shot's
   premise ("every comparison is one against one") is wrong; the proposed interaction cannot test it.
2. Important: with the own prototype built from K − 1 windows and the others from K, prototype norms
   differ on the sphere and negatives look closer by geometry; no scale or temperature. Neither cited
   source uses this mix (GE2E: cosine with learned scale and bias; Chung et al.: one query per speaker,
   every prototype from M − 1).
3. Important: Snell et al.'s Euclidean-over-cosine evidence is for unnormalised embeddings; on the unit
   sphere squared Euclidean is 2 − 2 cos.
4. Important: the D6 pilot may change the step grid after D5b, breaking reuse of the K = 4 runs; the
   record does not say what happens to a winning challenger's runs.
5. Important: per-K tuning on 5 inner validation subjects, and unequal windows seen per step (24 vs 132),
   confound K.
6. Important: the interaction test reuses a threshold calibrated for another quantity; `sd_seed` is
   undefined; averaging k = 10 and 200 dilutes the claim; only a crossover is a scale-free prediction.
7. Important: P16 is confirmed by almost anything; the drop rule (6 of 10) and the support rule (8 of 10)
   are asymmetric; outcomes are not mutually exclusive.
8. Important: "never easier" holds only in expectation; fold-specific luck is shared with A3; choosing K
   at P = 12 says nothing about the pre-training batch shape.
9. Minor: two challengers at one threshold; the tie rule; decision 007's per-seed-pairing rule; the EER
   guardrail issue (decision 002) biases towards K = 4.
10. Minor: the inner split has exactly 12 subjects (every batch holds all), the full folds draw 12 of 17.
11. Minor: Hermans gives GPU memory as the reason for the batch size of 72, not for K = 4; Musgrave gives no
    reason for C = 8, M = 4, and "roughly the same" is in §4.1; Chung's test score is itself a mean of
    10 × 10 crop similarities. Quotes verified as accurate: Snell §2.6, Chung §3.4 and Table 2, GE2E Eq. 8
    and N = 64, M = 10, Type2Branch §IV-A.
12. Minor: no time cap for D5b (150 fine-tunes + tuning runs).

## Result (2026-12-05, `docs/experiments.md`, entry "d5b", commit `a29ee7b`)

| K | steps | pooled AUC, mean over k (seed sd) | − K = 4 | folds + | seed pairings + | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1000 | 0.8587 (0.0063) | +0.0094 | 8 / 10 | 4 / 5 | inconclusive |
| 4 | 500 | 0.8493 (0.0038) | — | — | — | default |
| 11 | 182 | 0.8287 (0.0099) | −0.0206 | 1 / 10 | 0 / 5 | inconclusive |

sd_seed = 0.0099, threshold 0.0297. **Decision: K = 4 stays** (rule 1). P15 held, including the ordering.
External arms use K = 4 (CA-159 K = 3), P = 32 (P = 42 for CA-159). Wall-clock 38 minutes, inside the 2-hour cap.
