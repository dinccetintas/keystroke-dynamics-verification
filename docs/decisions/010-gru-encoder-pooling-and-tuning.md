# 010 — GRU encoder (A0): pooling, tuning grid and the C − B pooling test

- **Date:** 2026-12-04
- **Status:** accepted (2026-12-04): the author accepted the whole record, including the proposals
- **Phase:** encoder

## Question

Decision 008 (item 8) fixes the encoder's family (bidirectional GRU, 2 layers × 64 units, key embedding
of 8, one shift bit, d = 64) and decision 009 its batch and loss. Three things remain open before the
first encoder run (step D5): how the GRU's 10 outputs become one vector, how the learning rate and
step count are chosen, and what is fixed by default so that the grid stays at 2 × 2. This record fixes
them before any encoder number exists.

## Sources (read from the papers)

- **Keystroke work does not say how it reduces the sequence.** TypeNet (arXiv 2101.05570 v3, §4.2):
  "the output of the model f(x) is an array of size 1 × 128", with no pooling or last-state step named.
  Type2Branch (arXiv 2405.01088 v2, §III-D): the convolution branch "utilizes global average pooling";
  the GRU branch's reduction is not stated, in the text or in Fig. 3.
- **Speaker verification compares poolings.** Okabe et al. (arXiv 1803.10963, Tables 1 and 3): mean,
  statistics (mean + standard deviation), attentive mean, attentive statistics; EER % on SRE12
  2.57 / 1.58 / 1.99 / 1.47 and on VoxCeleb 4.70 / 4.19 / 4.52 / 3.85. Statistics pooling beat mean
  pooling on both, with hundreds of frames per utterance, not 10.
- **Learning rates in use span 10⁻⁴ to 0.05:** TypeNet 0.05 (Adam, 200 epochs × 150 batches × 512);
  Type2Branch 10⁻⁴, fixed, early stopping after 18 epochs of 20,000 steps; Chung et al. (arXiv
  2003.11982, §3.3) and Snell et al. (arXiv 1703.05175, §3.1) 10⁻³. None trains on 17 identities.
- **Type2Branch ablation, corrected reading:** unidirectional recurrence 8.61 against recurrent-only 6.88
  (+25.1%, relative to the recurrent-only row, not to the full model); no run count or interval is given.
  Decision 008, item 8 calls these "single runs"; the paper does not say so.

## Choices

### 1. Pooling: C, mean and standard deviation over time (user's choice, 2026-12-04)

The bidirectional GRU gives 10 output vectors of 128 (64 per direction). Per window:
mean over the 10 positions (128) and standard deviation over the 10 positions (128), concatenated
(256), then one linear layer to d = 64. The standard deviation is `sqrt(var + 1e-5)`, so its gradient
stays finite when the 10 outputs are equal. Only the window's own 10 positions enter; nothing from
other windows or subjects.

| Option | For | Against |
| --- | --- | --- |
| A. Last state of each direction | Simplest; common in RNN classifiers | Weights the window's ends; no source for keystrokes |
| B. Mean over time → linear | The convolution branch of Type2Branch; Chung et al.'s VGG-M-40 | Discards how the window varies |
| **C. Mean + sd over time → linear (chosen)** | Okabe et al.: better than B on both their sets; sd describes rhythm consistency inside the window | Evidence from speech with hundreds of frames; sd may shift with missing timings (tested in D8) |
| D. Attentive statistics | Best in Okabe et al. | Adds an attention layer to explain and tune; not for the first step |

### 2. Tuning grid: A (user's choice, 2026-12-04)

- Learning rate ∈ {0.001, 0.0003} × steps ∈ {500, 2000}; K = 4, P = 12 (decision 009); Adam with
  default betas, fixed rate, no schedule, no weight decay, no gradient clipping, no dropout.
- **Where:** the inner split of decision 007: the 17 training subjects of the tuning fold (repetition 0,
  half 0) are split 12 / 5. **Proposed rule for the split:** the 17 subjects sorted as strings, shuffled
  with `numpy.random.default_rng(2027)`, the first 12 train, the last 5 validate; written once to
  `configs/inner_split.json` and committed before any grid run. Input statistics come from the 12.
- **Score:** the primary metric (pooled AUC, mean over k = 10 and 200, primary scorer) on the 5 inner
  validation subjects, with the brief's protocol among those 5 (each has 4 impostors).
- **Proposed seeds:** 3 seeds per configuration (12 runs); the configuration with the highest
  seed-mean wins. **Proposed tie rule:** if the best and the cheaper configuration (fewer steps, then the
  higher learning rate) differ by less than the seed standard deviation of the best, the cheaper one is
  kept. Reason: 5 validation subjects separate configurations poorly; this states in advance how a
  near tie is read.
- The losses of every run are logged (a falling loss is the run's sanity check). No dev-CV validation
  subject and no evaluation subject takes part.

### 3. Fixed by default (not tuned; each stated so it can be questioned)

- Loss initial scale and bias w = 10, b = −5 (decision 009; in `models/loss.py`).
- Initialisation: PyTorch defaults; the seed sets initialisation, batch order and masking.
- Training-time masking on (decision 008, item 5).

## Cost measurement (D5, before the grid)

Wall-clock per training step at P × K = 12 × 4 (4 threads), time to embed and score one fold, and the
projected totals for: the grid (12 runs), D5b (decision 009: up to 150 runs, 2-hour cap) and decision
007's minimum set. Logged in `docs/experiments.md`; if a projection breaks a cap, the author is told
before that step.

## Proposed follow-up experiment: C − B (not run in D5)

**Question:** does the standard deviation over the window carry identity beyond the mean, on 10
keystrokes? It is the one part of choice 1 without keystroke evidence.

- **Arms:** C (chosen) and B (mean only → linear → 64). Only the pooling changes; B's linear layer
  takes 128 inputs instead of 256.
- **When:** after the D6 pilot freezes the step count, with C's tuned configuration for both arms (as
  decision 009 does for K: a small advantage to the default, stated). 5 seeds paired by index × 10
  folds; decision 007's seed rules and decision 002's threshold.
- **Rule:** B replaces C only if B is really better; otherwise C stays (it is the chosen default).
- **Prediction (to be confirmed before the run):** inconclusive; point estimate C − B in [0, +0.01]. With
  10 positions the sd is a noisy estimate, and the GRU's states already mix neighbouring positions.
- **Cost:** 50 fine-tunes, about the same as one A0 arm.
- **Link to D8:** if the sd shifts with missing timings, C may lose robustness that B keeps. D8 measures
  robustness with C only; running C − B also at p > 0 would answer that, at no extra training.

## Predictions (written before any encoder run)

- **P14 (plan) now reads against E1:** A0 does not beat E1 (WCCN, 0.9022; `docs/experiments.md`, entry
  "linear"). E1 is the system's bar since D4.
- **P16:** on the inner split, the losses fall in every grid run, and 2000 steps beat 500 at the same
  learning rate by less than the tie rule's margin (17 identities saturate early).

## Decision

Accepted by the author on 2026-12-04 as written: pooling C; grid A on the inner split drawn with
`default_rng(2027)` (12 / 5); 3 seeds per configuration, highest seed-mean wins, with the tie rule towards
the cheaper configuration; P16; the C − B test after the D6 pilot, with its prediction as written
(inconclusive, C − B in [0, +0.01]). Changes from now on need a new record.

## Risks and follow-ups

- The grid is chosen on 5 validation subjects; its choice is noisy. The tie rule and the 3 seeds limit
  how much one lucky configuration can win by.
- The C − B test and D8 interact (above).

## Result of the grid (2026-12-04, `docs/experiments.md`, entry "gru-grid", commit `ecb33b9`)

| steps | lr | seed-mean AUC (inner, 5 subjects) | seed sd |
| --- | --- | --- | --- |
| 500 | 0.001 | 0.9103 | 0.0120 |
| **500** | **0.0003** | **0.9198** | 0.0063 |
| 2000 | 0.001 | 0.9136 | 0.0052 |
| 2000 | 0.0003 | 0.9154 | 0.0224 |

**Chosen: 500 steps, learning rate 0.0003** (highest seed-mean; no cheaper configuration within one seed sd).
It is frozen for D5b and decision 007's A0 unless the D6 pilot changes the step count (decision 007 allows
that for compute only). P16 held in part (losses always fell; at lr 0.0003 the 2000-step runs scored lower,
within the margin). The inner AUCs are not comparable with the 10-fold numbers.
