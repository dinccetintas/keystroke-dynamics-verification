# 012 — How decision 007's runs are carried out (D7)

- **Date:** 2026-12-05
- **Status:** accepted (2026-12-05), before any D7 run. Readings of decision 007. None changes an arm, a control or the decision rule of decision 007.
- **Phase:** encoder

## What is already fixed

Decision 007 (arms, controls, rule), 008 (pipeline), 009 (K = 4, P = 32; CA-159 K = 3, P = 42), 010 (A0's
configuration: 500 steps, lr 0.0003; the grid and its choice rule), 011 (5,000 pre-training steps, external
scaler, encoder weights carried, gate details).

## Readings

1. **A3 pre-training:** Aalto + CA-159 train users; one source per batch, sources drawn in proportion to their
   windows (decision 008, item 6: about 3% CA-159 batches); 5,000 steps, lr 0.001; scaler fitted on the Aalto
   and CA-159 train windows together.
2. **Gate first:** each A3 pre-training (every seed) passes the sanity gate on Aalto and on CA-159 (margin ≥ 0.05
   over its own random weights) before any CMU number is computed with it.
3. **A3's own grid** (decision 007: each arm picks its configuration on the inner split): the same 4
   configurations and choice rule as A0 (decision 010), fine-tuning from A3 pre-trainings with seeds 0, 1, 2.
   **Final runs use fresh seeds:** A0 seeds 100-104, A3 pre-training and fine-tuning seeds 100-102 (paired). As
   for A0 after D5b (decision 009), no run that took part in a choice is reported as a result.
4. **Unequal seed counts:** the seed-averaged difference is A3's mean over its 3 seeds minus A0's mean over its 5,
   per fold; rule 3 ("positive for every seed pairing") is checked on the shared seeds 100-102. sd_seed is the
   larger of A0's (5 seeds) and A3's (3 seeds); the threshold is max(0.011, 3 × sd_seed).
5. **Zero-shot:** each final A3 pre-training is also scored on the 10 folds without fine-tuning (external scaler),
   descriptive only.
6. **Reported against:** A0 (the decision), and the baseline (0.8537), the by-type no-learning row (0.8554) and
   E1 (0.9022), each per k.
7. **Conditional runs** (shuffled labels, A1, A2, dose) only if A3 − A0 is real, as decision 007 says.

## Predictions

Decision 007's P9 (A3 zero-shot does not beat A0; A3 fine-tuned does, by more than the threshold, mostly at
k = 10), P12's CA-159 half (CA-159 passes the gate), and the plan's P14 (A0 does not beat E1) stand as written.
Added before the run, in light of D5b's seed spread:
- **P20:** the threshold lands between 0.012 and 0.030 (sd_seed 0.004-0.010).
- **P21:** A3 fine-tuned does not beat E1 (0.9022).

## Result (2026-12-06, `docs/experiments.md`, entry "d7")

Every A3 pre-training passed both gates. A3's grid chose 2,000 steps at lr 0.001. **A3 − A0 = +0.0477** against
a threshold of 0.0230 (sd_seed 0.0077, A0's), 10/10 folds and 3/3 seed pairings positive, guardrails improve:
**real**. Zero-shot A3 does not beat A0 (−0.0030). A3 against E1: −0.0095, inconclusive. P9, P12, P14, P20 and
P21 held. Decision 007's conditional runs follow, shuffled labels first (decision 013).
