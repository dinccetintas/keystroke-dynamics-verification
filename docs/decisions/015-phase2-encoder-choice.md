# 015 — Which encoder Phase 2 carries forward

- **Date:** 2026-12-06
- **Status:** accepted (2026-12-06), after the proposal below. It settles a conflict
  between two accepted records (007 and 008, item 9).
- **Phase:** encoder

## Question

Decision 007 ("What the final model is") carries one encoder forward, "chosen from {baseline features, A0, A3}
with the decision 002 rule. On ties the simpler one wins." Decision 008, item 9 was accepted later and made E1
(WCCN on the 19 encoder inputs) "the system's bar from now on". Does E1 enter the choice, and by which comparison?

## The two readings and what each carries

| Reading | Candidate set | Outcome |
| --- | --- | --- |
| **Literal 007** | {baseline, A0, A3} | **A3**: A3 − baseline +0.0390 and A3 − A0 +0.0477, both real (entry "d7") |
| **E1 as the bar (recommended)** | {E1, A0, A3} | **E1**: A3 − E1 and E1 − A3 both inconclusive (below); tie → the simpler model |

The reading matters only because the outcome was a tie, and the tie was known (entry "d7") before this record was
written. This record is therefore a reading made after the result, and is labelled so.

**For the literal reading:** decision 007's set came out of its review ("the baseline is included in the choice");
decision 008, item 9 did not amend it; decision 012 (written before D7) called A3 − A0 "the decision" and listed E1
only under "reported against".

**For E1 as the bar, with what was written before any D7 result:**
- Decision 002, rule 2: "anything less [than really better] is recorded as inconclusive, and the simpler model is
  kept." The set in 007 named the baseline because the baseline was the bar when 007 was written.
- Entry "linear" (2026-12-04, before any encoder ran): "E1 (WCCN, 0.9022) is the new bar for the whole system; by
  decision 002 the simpler model is kept on ties, so **an encoder must now beat E1, not only the baseline**."
- Decision 010 (P14) and decision 012 (reading 6) compare every arm with E1.
- Carrying A3 would ship a model that was never shown better than the system's bar, which is simpler and ahead in
  7 of 10 folds.

## The comparison (if E1 is in the set)

1. Decision 007's seed rules (`compare_seeded`), E1 (deterministic) paired with every A3 seed. sd_seed is the larger
   of the two arms', i.e. A3's own, 0.0041 (threshold 0.0123), as in decisions 013 and 014. Decision 007's text
   could also be read as A0's 0.0077 (threshold 0.0230); both were computed and agree. **If they had disagreed, the
   lower threshold (0.0123) would govern**, because it gives A3 its best chance against the incumbent.
2. Both directions are reported. Outcome-wise this adds nothing (a tie and "E1 real" both carry E1); it is reporting.
3. **What counts as a candidate, one rule for all:** a model enters the choice if a pre-registered record made it
   a candidate or the bar. A1, A2 and the shuffled control were made secondary arms ("Every other contrast is
   secondary... they cannot stand in for it", decision 007), never candidates or the bar. They are compared with E1
   below, descriptively. A1 ties A3 (−0.0010) and is somewhat simpler (one source); it would not change the outcome.

**"Simpler"**, so it can be checked:

| | E1 (WCCN) | A3 |
| --- | --- | --- |
| Fitted quantities | 19 means, 19 sds, one 19 × 19 triangular factor (190 numbers), closed form | 121,680 weights, gradient descent |
| Data | CMU training subjects only | 15,462 Aalto + 124 CA-159 people, then CMU |
| Randomness | none | 3 seeds; seed sd 0.0041 |
| Choices made on dev-CV | WCCN over LDA (decision 008, item 9) | a 4-configuration grid; pre-training steps (decision 011) |
| Dependencies | NumPy | PyTorch; external downloads and parsers |

E1 is simpler on every row. What E1 does, stated honestly: it decorrelates the 19 timings with the training half's
within-subject covariance, but most of its gain needs no labels (entry "linear-shuffled": shuffled-label WCCN gets
+0.0341 of E1's +0.0389 over the control row).

## Predictions (written before `scripts/encoder_choice.py` ran)

- **PE:** E1, refitted per fold, reproduces entry "linear" (k = 10 0.8607, k = 200 0.9436).
- **P28:** A3 − E1 inconclusive under both sd_seed values; E1 − A3 inconclusive too, E1 ahead in 7 of 10 folds.
- **P29:** per-fold paired intervals of A3 − E1: at k = 10 at most 3 of 30 below zero and none above; at k = 200 at
  most 2 of 30 on either side.
- **P30:** A1, A2 and the shuffled control each inconclusive against E1, all with negative point estimates.

## Result (`docs/experiments.md`, entry "encoder-choice")

| Comparison (pooled AUC, 10-fold mean over k) | Difference | Folds positive | Seed pairings | k = 10 | k = 200 | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| A3 − E1 (threshold 0.0123) | −0.0095 | 3 / 10 | 0 / 3 | −0.0179 (2/10) | −0.0011 (6/10) | inconclusive |
| A3 − E1 (threshold 0.0230) | −0.0095 | 3 / 10 | 0 / 3 | | | inconclusive |
| E1 − A3 (threshold 0.0123) | +0.0095 | 7 / 10 | 3 / 3 | | | inconclusive (rules 1 and 2 fail) |
| A1 − E1 (descriptive) | −0.0085 | 4 / 10 | 0 / 3 | −0.0148 | −0.0022 | inconclusive |
| A2 − E1 (descriptive) | −0.0126 | 3 / 10 | 0 / 3 | −0.0213 | −0.0039 | inconclusive |
| shuffled − E1 (descriptive) | −0.0291 | 0 / 10 | 0 / 3 | −0.0450 | −0.0133 | inconclusive |

E1 − A3 is 0.0028 below its threshold, outside decision 002's ±0.002 band, so no A/A rerun is needed. Paired
intervals of A3 − E1 (30 per k): AUC at k = 10 mean [−0.072, +0.029], 3 below zero and 1 above; at k = 200
[−0.024, +0.017], 4 below and 0 above. Guardrails: A3's EER is 0.0078 worse than E1's (beyond the 0.005 limit), so
even a passing AUC difference would have been vetoed.

Predictions: PE, P28 and P30 held. **P29 failed** in its counts: one k = 10 interval lies above zero and four at
k = 200 below (predicted at most 2). The intervals lean towards E1 slightly more than predicted; the verdict does
not change.

## Decision

**E1 is carried forward** (user's decision, 2026-12-06), as recommended. Under the recommended reading the outcome is a tie and the simpler model is kept; under either
threshold the numbers point the same way, and the point estimates favour E1 at both k. The literal reading
(A3) was presented with its arguments and not chosen.

## Consequences

- **Phase 3** varies the verifier (scorer, normalisation, one- or two-class) on E1. The final system is refitted
  on the 34 development subjects with the same recipe (plan, "final retraining").
- **"Learn an embedding" (brief, Part 2).** E1 is a learned linear embedding, d = 19, fitted with subject labels;
  the report says plainly that most of its gain is label-free whitening, and that the learned sequence encoder
  (A3) could not be told apart from it. D9's genuine-vs-impostor distance figure is drawn for E1 (and A3 beside it).
- **"With and without Part 1 data"** is answered by the GRU pair, on dev-CV: A3 − A0 +0.0477, real; of it about
  +0.028 needs no identity labels (decision 013). The report says: external data helped the sequence encoder, which
  then could not be told apart from a linear whitening of the same inputs (point estimates favour E1, k = 10
  −0.0179). Not "external data did not help".
- **Evaluation-set numbers.** The brief asks for results with and without Part 1 data and for scores of the
  baseline and the best model. Which models get evaluation numbers (E1 and the baseline only, or A0 and A3 too) is
  fixed in the freeze record (Phase 3), before the lock opens; if only E1 and the baseline, the report states that
  the with/without comparison is dev-CV only.
- **Cohort and background set (Phase 3).** E1's inputs are tied to the CMU password's ten key positions. External
  free-text windows have the same shape but not the same meaning per position; they are not expected to transfer
  (untested). Phase 3's cohort and background set come from development subjects unless a new record argues
  otherwise.
- **D8 (robustness, missing and noisy timings).** Decision 008, item 5 was pre-registered on the GRU; E1 has no
  missing-timing design. A new record before D8 fixes E1's rule for missing values (for example the training mean,
  i.e. 0 after standardisation, before WCCN; or the conditional mean given the observed timings) and the noise
  grid. **Fixed now, to avoid a forking path:** D8 results are reported for E1, A3 and the baseline, but they do
  not reopen this choice. If E1 degrades much faster than A3, the report says so and names it as the main
  limitation of the carried model.
- **Not part of this choice.** A WCCN back-end on A3's embeddings would combine the two gains (label-free
  decorrelation; pre-training). It would mean carrying A3, i.e. reopening this choice, so it needs its own record
  and decision.

## Sources

- Decisions 002 (rule 2; amendment 1), 007 ("What the final model is"; seed rules), 008 (item 9), 010 (P14),
  012 (readings 4 and 6), 013, 014.
- `docs/experiments.md`: entries "linear" (Consequence line), "linear-shuffled", "d7", "d7-intervals",
  "d7-shuffled", "d7-attribution", "encoder-choice".
- Review record: one independent reviewer read 002, 007, 008, 010, 012-014 and the first draft. Changes: the
  literal reading and its outcome are stated and the record is put up for an explicit decision;
  the pre-result "linear" Consequence line is cited; one rule for candidates; which threshold governs; D8 fixed in
  advance as reporting-only; evaluation-number and "learn an embedding" consequences added; WCCN-on-A3 no longer
  placed in the verifier axis; minor wording corrections.
