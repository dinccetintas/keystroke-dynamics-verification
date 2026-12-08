# 014 — A1, A2 and the dose-response, as decision 007 triggers them

- **Date:** 2026-12-06
- **Status:** accepted (2026-12-06), before any A1, A2 or dose run. Readings of decision 007. None changes an arm, a control or the decision rule of decision 007. Reading 6 records
  one premise of decision 007 that the data does not meet.
- **Phase:** encoder

## Why now

A3 − A0 is real (entry "d7") and the shuffled control has run (decision 013, entry "d7-shuffled"). Decision 007's
next conditional runs are A1 (+Aalto) and A2 (+CA-159), then the dose-response. Compute so far: about 1.3 h of
D7 training plus 0.4 h of reproductions for the intervals, inside the 6-hour budget. The estimate for this record
is 2-2.5 h, so A1, A2 and the dose all fit.

## Readings

1. **A1 and A2 are A3 with one source.** A1: Aalto train users (after the 8 ms clock-grid filter), P = 32,
   K = 4. A2: CA-159 train users, P = 42, K = 3 (decision 009). Both use 5,000 steps at lr 0.001 (decision 007:
   every external arm gets the same steps) and the same code path as A3 (`pretrain_mixed` with one source).
2. **Scaler:** each arm's own, fitted on its own source's train windows (decision 011: an external arm carries
   the scaler its pre-training used).
3. **Gate:** the stop rule is the arm's own source: the margin over random weights must be at least 0.05 there.
   The other source is scored and reported but does not stop the arm. The gate exists to catch broken training,
   and a model trained on one source failing to transfer to the other is not broken training. If an arm fails
   on its own source, it is reported as "untested" (decision 007).
4. **Each arm's own grid** (decision 007): the same 4 configurations and choice rule as A0 and A3, on the inner
   split, fine-tuned from pre-training seeds 0, 1, 2. Final runs use pre-training and fine-tuning seeds
   100-102 (paired), as A3. Zero-shot is scored, descriptive only.
5. **Comparisons (secondary; they explain A3 − A0 and cannot replace it).** Each uses decision 007's seed rules,
   with sd_seed the larger of the two arms':
   - A1 − A0 and A2 − A0;
   - A3 − A1 and A3 − A2 (what the other source adds).
   Each arm also gets per-fold paired intervals against the baseline and A0, as in entry "d7-intervals".
6. **Dose points.** These are Aalto-only pre-trainings on 124 users and on 1,000 users, with all users being A1.
   - The users come from one seeded draw over the sorted train users (`gate_users`, seed 7), so the 124 users are
     inside the 1,000.
   - Everything else is A1's: steps, P, K, scaler (A1's, fitted on all Aalto train users, because the scaler uses
     no labels and must not change along the curve), and **A1's chosen fine-tuning configuration**. There is no
     grid per point: the curve varies one thing, the number of users.
   - Seeds are 100-102.
7. **The identity match does not hold.** Decision 007 says the 124-user point "matches CA-159's train users and
   windows per person". The data cannot do that. Aalto has 48 windows per user (at most 75) and CA-159 has 184
   (at least 106). The 124-user point therefore matches users only; CA-159 brings about 3.8 times as many
   windows. P11 is tested as written, but a result for A2 is read as "per identity and per window together",
   not per identity alone.
8. **Dose comparisons:**
   - all − 1,000 under the decision rule. Only if it passes does the report say "more people help" (decision 007).
   - 1,000 − 124 and A2 − Aalto-124 (P11) are reported with the same rule. They are descriptive for the claim.

## Predictions (written before the runs)

- **P11 (decision 007)** stands: A2 helps at least as much as the 124-user Aalto point (A2's mean AUC ≥
  Aalto-124's).
- **P24:** A1 − A0 is real, and A3 − A1 is inconclusive. Aalto is 97% of A3's batches.
- **P25:** A2 − A0 is real but smaller than A1 − A0. Reason: the shuffled control shows +0.028 without any
  identity signal, and A2 keeps that recipe.
- **P26:** each arm passes the gate on its own source. A2's margin on Aalto (other source) is below A1's.
- **P27:** all − 1,000 is inconclusive.

## Not in this record

- Separating the label-free share (decision 013): the external scaler and A3's fine-tuning configuration against
  pre-training itself. An A0 run with A3's configuration would be post-hoc under decision 007. It is listed for
  the report and run only if the author asks or budget remains after this record.

## Result (2026-12-06, `docs/experiments.md`, entry "d7-attribution")

- Every pre-training passed the gate on its own source.
- Choices on the inner split: A1 chose 2,000 steps at lr 0.001, A2 chose 500 steps at lr 0.001 (tie rule).
- A1 − A0 +0.0487 and A2 − A0 +0.0446, both **real**.
- A3 − A1 (−0.0010) and A3 − A2 (+0.0031): **inconclusive**.
- Dose: all − 1,000 +0.0043 and 1,000 − 124 +0.0013, both inconclusive. A2 − Aalto-124 +0.0014, inconclusive.
- Predictions: P24, P26 and P27 held. P25 held only as point estimates. P11 held literally, but the difference is
  inconclusive.
- **Outcome:** any one source, from 124 people up, gives the whole external-data gain. Neither source adds to the
  other, and more people do not add within this budget. With decision 013, about 0.028 of the gain needs no
  identity labels and about 0.015-0.020 does. "More people help" is **not** claimed.
- Decision 007's conditional runs are complete. Compute used: about 3.9 of the 6 hours, pilot included.
