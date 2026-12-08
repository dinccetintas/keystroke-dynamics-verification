# 011 — Pre-training path, sanity gate details and the D6 pilot

- **Date:** 2026-12-05
- **Status:** accepted (2026-12-05), written down before any pre-training run.
- **Phase:** encoder

## Question

Decision 007 fixes the arms, the sanity gate and the pilot, but leaves four things open that the code needs:
how many pre-training steps, which statistics standardise the input when pre-training is shared across folds,
what carries over from pre-training to fine-tuning, and the gate's unstated details. This record fixes them
before the pilot (step D6).

## Facts (measured 2026-12-05)

- After the clock-grid filter: Aalto train 15,462 users / 742,776 windows; Aalto val 3,878 users / 186,492
  windows (at least 14 windows and 10 sentences per user); CA-159 train 124 / 22,798; CA-159 val 31 / 5,715
  (at least 131 windows and 5 sessions per user). Loading all of it takes about 25 s.
- GRU step cost (decision 009, D5 "cost"): 128 windows ≈ 17 ms; 48 windows 14.8 ms.
- Decision 007's minimum run set needs about 16 minutes besides pre-training (A0: 50 runs of 500 steps;
  A3: 30 fine-tunes), leaving about 55 minutes per pre-training seed inside half of the 6-hour budget.

## Choices

### 1. Pre-training steps: chosen by the sanity gate, capped at 50,000

The pilot pre-trains A1 (seed 0) and computes the Aalto gate AUC at 5,000, 10,000, 20,000 and 50,000 steps.
**Rule:** the step count is the first checkpoint whose next checkpoint adds less than 0.01 gate AUC; if every
step adds 0.01 or more, 50,000. All external arms then use that count (decision 007). The gate uses external
validation users only, never CMU, so choosing by it leaks nothing into the CMU comparison. The cap (50,000 ≈
15 minutes) keeps the pilot short and stays well under the ~55-minute ceiling; if the curve is still rising at
50,000, that is reported, not chased.

### 2. One input scaler per arm × seed: fitted on the external train windows

Pre-training is shared by all 10 folds, so it cannot use any fold's CMU training half. The fine-tuned encoder
must read inputs on the scale it was pre-trained on. So in external arms **pre-training and fine-tuning both
use the scaler fitted on the external train windows** (Aalto in A1; Aalto + CA-159 in A3). This departs from the
letter of decision 007 ("CMU training half plus external train users"): CMU's 6,800 windows next to 742,776
would move the statistics by under 1%, and the pilot logs the actual difference. A0 keeps its per-fold CMU
scaler. No validation subject enters any scaler.

### 3. Fine-tuning carries the encoder's weights only

The loss head (scale w and bias b) restarts at w = 10, b = −5 and Adam restarts, as in A0. Then A1 − A0
differs only in the encoder's starting weights. Rejected: carrying the loss head too (its scale was learned
on 32-person batches; CMU batches hold 12).

### 4. Pre-training settings not tuned

Learning rate 0.001 (Chung et al. and Snell et al.; the middle of the published range, Adam, no
schedule; K = 4, P = 32 (decision 009); training-time masking on (decision 008, item 5); seed pairs
pre-training and fine-tuning (decision 007).

### 5. Sanity gate: the details decision 007 leaves open

Per source (Aalto: 500 val users drawn with `default_rng(2028)` from the 3,878; CA-159: all 31):
- **Enrolment:** the user's first 10 windows (window order: segments as they appear, keystrokes by index).
- **Genuine tests:** the user's windows from units (sentences, sessions) **not touched by the enrolment
  windows**, so a genuine window never shares a text with the enrolment.
- **Impostors:** 16 other users of the same source's gate set, drawn per user with `default_rng(2028)`; each
  contributes its first 10 windows.
- **Eligible:** users with 10 enrolment windows and at least one genuine test window (every user here).
- **Score:** the primary scorer (decision 008, item 1); **metric:** pooled AUC over all users.
- **Pass:** the pre-trained encoder beats the same architecture with its untrained initial weights (same seed,
  same scaler) by at least 0.05 AUC (decision 007).

## Pilot (D6), as decision 007 allows

- A1 pre-training, seed 0, to 50,000 steps, with the gate at the checkpoints above (Aalto; CA-159 reported as
  transfer, descriptive). The random-weights gate is computed once.
- Wall-clock per pre-training step; fine-tuning time of A0 and A1 on the tuning fold (500 steps, lr 0.0003,
  decision 010). **No CMU validation metric is computed.**
- The pilot may change only the pre-training step count (by rule 1) and the Aalto user count.

## Predictions (written before the pilot)

- **P12 (decision 007), Aalto half:** the pre-trained encoder beats random weights on the Aalto gate by more
  than 0.10.
- **P17:** pre-training costs 15-25 ms per step (50,000 steps in 13-21 minutes).
- **P18:** random weights reach 0.70-0.85 on the Aalto gate (an untrained GRU still passes timing
  differences through); rule 1 stops at 20,000 steps.
- **P19:** the A1 encoder also passes the CA-159 gate margin (transfer from Aalto to another free-text source).

## Risks

- The gate compares with random weights, a weak bar; passing says the training works, not that it helps CMU.
- Choosing steps on the gate favours external-domain fit; the CMU comparison stays the referee.

## Pilot result (2026-12-05, `docs/experiments.md`, entry "pilot", commit `52a7ad9`)

| encoder | Aalto gate AUC | CA-159 gate AUC |
| --- | --- | --- |
| random weights | 0.7733 | 0.7768 |
| A1, 5,000 / 10,000 / 20,000 / 50,000 steps | 0.9446 / 0.9519 / 0.9572 / 0.9618 | 0.9067 / 0.9221 / 0.9189 / 0.9231 |

**Pre-training steps fixed at 5,000** by rule 1 (10,000 adds 0.0073). The A1 encoder passes the gate on both
sources (margins +0.171 and +0.130). 23.5 ms per step. Scaler shift from adding CMU windows: at most 0.38%.
P12 (Aalto), P17 and P19 held; P18 held for the random-weights range and failed for the stopping point.
