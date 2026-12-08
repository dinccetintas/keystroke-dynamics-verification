# 007 — Pre-registered protocol: does external data help on CMU dev-CV?

- **Date:** 2026-12-03
- **Status:** accepted (2026-12-04), after one independent review and amendments from decision 008;
  written and accepted before any encoder was trained (no arm has been run)
- **Phase:** encoder

## Question

Phase 1 showed that the external data is parsed correctly. It did not show that the data is useful. The
brief asks for results with and without Part 1 data, and for "what helped, what didn't, and how you
know". This record fixes how that is measured **before** any result exists, so the result cannot shape
the comparison. CMU development cross-validation is the referee (decisions 001, 002). Evaluation
subjects are never used.

## Fixed in every arm

- **Encoder.** One architecture and one input pipeline: window, input transform, NaN mask, clock
  handling and Enter handling (the Phase 2 decisions, decision 008). One embedding size, one loss. All
  of these are chosen on the CMU-only arm, on the tuning fold only (below), so any bias favours CMU-only.
- **Verifier.** One fixed verifier on the embeddings throughout Phase 2. It uses no cohort and no
  background set, so arms differ only in the encoder. Phase 3 varies the verifier.
- **Statistics.** Input standardisation and transform statistics are computed per fold from the CMU
  training half. In external arms the external **train** users are added. Validation-half subjects
  never enter these statistics.
- **External validation users.** The `val` users in `data/<source>_user_ids.txt` serve only the
  sanity gate. They never enter pre-training, early stopping or CMU tuning.
- **Batches.** Every batch holds windows from one source; external windows never share a batch with
  CMU. A positive pair always comes from different units: different sentences (Aalto), different
  sessions (CA-159) or different attempts (CMU).
- **Pre-training.** Pre-training never sees CMU, so it runs once per arm × seed and is shared by all
  10 folds. All external arms get the same number of pre-training steps.
- **Users available.** Aalto: 16,000 train users and 4,000 val users, minus those on an 8 ms clock
  grid (decision 008, item 3). CA-159: 124 train and 31 val
  users (from the committed ID lists).

## Tuning (equal budget)

- **Grid.** One shared grid of 4 configurations: 2 learning rates × 2 numbers of CMU training steps.
- **Choice per arm.** Each arm picks its own best configuration, because a pre-trained arm may want
  fewer steps or a lower learning rate.
- **Where.** The choice is made on an inner split (12 training / 5 validation subjects) of the 17
  **training** subjects of the tuning fold (repetition 0, half 0). No dev-CV validation subject takes
  part in the choice.
- **After.** The chosen configuration is frozen and run on all 10 folds. All 4 configurations of every
  arm are logged in `docs/experiments.md`.

## Arms

| Arm | Pre-training | Then | Role |
| --- | --- | --- | --- |
| A0 CMU-only | none | train on the fold's 17 CMU subjects | "without Part 1 data" |
| A3 +both | Aalto + CA-159 train users | fine-tune on the fold's 17 CMU subjects | **primary contrast**: "with Part 1 data" (decision 005) |
| A1 +Aalto | Aalto train users | fine-tune | attribution (conditional) |
| A2 +CA-159 | CA-159 train users | fine-tune | attribution (conditional) |

- **"Without Part 1 data"** means no external data anywhere: not in the encoder, the cohort or the
  background set.
- **Primary contrast: A3 − A0.** Every other contrast is secondary and is labelled so. Secondary
  contrasts explain the primary result; they cannot stand in for it.
- **Zero-shot.** Each external arm is also scored before CMU fine-tuning. This is descriptive: it
  separates "the external encoder transfers as it is" from "it is a better starting point".

## Controls

1. **Sanity gate (always, before any CMU number).**
   - Data: a fixed, seeded set of 500 Aalto val users and all 31 CA-159 val users.
   - Enrolment: each user's first 10 windows. Test: that user's later windows (genuine) and 10 windows
     from each of 16 other val users (impostors). This mirrors the CMU protocol's shape.
   - Metric: pooled AUC with the fixed verifier.
   - **Pass:** the pre-trained encoder beats the same encoder with random weights by at least 0.05 AUC.
   - On failure, the problem is our training, not the data. At most two training fixes are tried, each
     logged. If both fail, the source is reported as "could not be learned, untested on CMU".
2. **Shuffled-label control (only if A3 − A0 passes).** The A3 recipe with person labels shuffled
   across sentences (Aalto) and sessions (CA-159). Timing content stays; identity is destroyed.
   - A3 > shuffled, and shuffled ≈ A0: the gain comes from learning who is who.
   - A3 ≈ shuffled > A0: the gain comes from pre-training **without identity signal** (input statistics,
     initialisation, extra optimisation), not from identities.
3. **Dose-response (only if A3 − A0 passes).**
   - Aalto-only pre-training on 124 users, 1,000 users and all train users left after the grid filter (= A1).
   - The 124-user point matches CA-159's train users and windows per person. It tests H8: per identity,
     is CA-159 worth more than Aalto?
   - Pre-training steps stay fixed, so fewer users means more passes per user. That confound is stated
     in the report.
   - "More people help" is claimed only if all − 1,000 passes the decision rule. Otherwise the curve
     is descriptive.
4. **Shortcut checks: settled by decision 008 instead.** Enter is removed from every input (008, item
   2) and Aalto users on an 8 ms clock grid are excluded (008, item 3), so neither cue reaches the
   encoder and no retrained check is needed.

## Noise and the decision rule

- **Seeds.** A0 is trained with 5 seeds, external arms with 3. A seed sets initialisation, batch order
  and dither noise. Pre-training and fine-tuning seeds are paired.
- **Threshold (amends decision 002).** Let `sd_seed` be the standard deviation of the 10-fold mean
  primary metric across seeds. It is measured on A0's 5 seeds and on A3's 3 seeds, and the larger
  value is used. The threshold is **max(0.008, 3 × sd_seed)** (0.008 became 0.011 before any arm ran:
  decision 002, amendment 1). This is conservative: it uses the spread
  of a single seed, while the comparison averages seeds.
- **A difference is real only if all of these hold:**
  1. the seed-averaged 10-fold mean difference exceeds the threshold;
  2. the per-fold difference (seed-averaged) is positive in at least 8 of 10 folds;
  3. the 10-fold mean difference is positive for **every** seed pairing. Pre-training is shared across
     folds, so a lucky pre-training seed moves all folds together, and rule 2 cannot see that;
  4. neither guardrail fails: EER worse by more than 0.005, or FNR@TNR99 worse by more than 0.02.

  Otherwise the difference is **inconclusive**. As decision 002 requires, if a result lands within
  ±0.002 of the threshold, the A/A test is rerun with more pairs before the call.
- **Reporting.** For every arm run: the primary metric and each `enroll_k` separately, with the mean
  per-fold paired subject-bootstrap interval, against both the baseline and A0.

## Pilot (engineering only)

- **Runs:** smallest model, A0 and A1, tuning fold, one seed.
- **Logged:** wall-clock time per step, and the sanity-gate AUC. No CMU validation metric is computed.
- **May change:** the compute plan (number of steps, number of Aalto users).
- **May not change:** the arms, the controls or the decision rule.

## Compute

At most **6 hours of wall-clock training** for all runs in this record.

- Minimum run set: A0 (5 seeds × 10 folds) and A3 (3 pre-trainings + 30 fine-tunes). The conditional
  runs come in this order: shuffled → A1, A2 → dose.
- The pilot's timing sizes the steps so that the minimum set fits in half of the budget.
- Whatever did not run is listed as **not run**, not as a negative result.

## What the final model is

Phase 2 carries forward one encoder, chosen from {baseline features, A0, A3} with the decision 002 rule.
On ties the simpler one wins. Possible outcomes:

- **A3 does not beat A0:** external data is reported as **"not shown to help"**, with its numbers.
- **A gate failure or the budget stops an arm:** the arm is reported as **"untested"**, not as
  unhelpful. Decision 005 allows dropping an arm only on CMU dev-CV evidence.

Nothing is re-run with new settings after a result is seen, except the conditional runs fixed above.
Any other re-run is logged as **post-hoc**: it can be reported, but it cannot change the headline.

## Hypotheses and predictions (written before any run)

- **P9 (H7):** A3 zero-shot does not beat A0. A3 fine-tuned does, by more than the threshold, and mostly
  at `enroll_k = 10`.
- **P10:** if the shuffled control runs, it does not beat A0 (inconclusive or worse).
- **P11 (H8, if the dose runs):** CA-159 (A2) helps at least as much as the identity-matched 124-user
  Aalto point.
- **P12:** both sources pass the sanity gate, Aalto by more than 0.10 AUC over random weights.

## Contribution

To be filled per arm: difference against the baseline (pooled AUC 0.854) and against A0, with fold
counts, seed pairings and intervals.

## Decision

Accepted by the author on 2026-12-04, as written above. Changes from now on need a new record;
any run outside this protocol is logged as post-hoc.

## Review record

An independent reviewer read decisions 001, 002, 005, 006 and the first draft. These findings changed
the protocol:

- **Tuning:**
  - per-arm choice from one shared grid, made on an inner split of training subjects;
  - removed the "9 folds without the tuning fold" report, which did not remove the bias.
- **Seeds:** added the per-seed-pairing rule and the A3 seed spread.
- **Shortcut tests:** reframed. They can explain a null result, not create a gain, so they became
  conditional checks.
- **User counts:** corrected to 16,000 / 124 train users.
- **Shuffled control:**
  - CA-159 positives now come from different sessions;
  - the reading is narrowed;
  - the control is made conditional.
- **Sanity gate:** given a protocol, and a margin over random weights instead of a bare 0.70.
- **Pilot:** no CMU metric.
- **Final model:** the baseline is included in the choice.
- **Leakage:** rules written down; wording on "untested" brought in line with decision 005.
- **Kept against the reviewer:** the dose-response was kept but made conditional, because the author asked
  for it. It costs nothing unless its condition is met.
- **Later, before acceptance:** the shortcut checks were replaced by input decisions (008, items 2 and 3).
  The Enter ablation was inconclusive, so Enter is removed; Aalto users on an 8 ms grid are excluded.

## Sources

- Decisions 001, 002, 005, 006; `docs/experiments.md` (baseline, A/A); `data/*_user_ids.txt`.
- Brief, "Data" (with and without Part 1 data) and "Part 2" (few identities, model selection).
