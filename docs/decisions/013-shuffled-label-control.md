# 013 — The shuffled-label control, as decision 007 triggers it

- **Date:** 2026-12-06
- **Status:** accepted (2026-12-06), before any shuffled-label run. Readings of decision 007. None changes an arm, a control or the decision rule of decision 007.
- **Phase:** encoder

## Why now

D7 found A3 − A0 real (+0.0477, threshold 0.0230; `docs/experiments.md`, entry "d7"). Decision 007 then runs
its conditional checks in a fixed order: shuffled labels first, then A1 and A2, then the dose-response. This
record fixes the details decision 007 leaves open for the first of them.

## Readings

1. **What is shuffled.** Every unit (Aalto sentence, CA-159 session) keeps its windows together and gets the
   person label of another unit, by one random permutation of the per-unit labels within each source. Timings,
   keys and units are untouched; only "who typed this unit" is destroyed. A fake person has exactly as many
   units as some real person had, so the sampler's K-units rule and the batch shapes are unchanged. Unit names
   are made unique (real person + unit), because CA-159 session names repeat across persons and would
   otherwise merge.
2. **The A3 recipe, unchanged:** the same sources, proportions, P and K, 5,000 steps at lr 0.001, the same
   scaler (it uses no labels), and A3's fine-tuning configuration (2,000 steps, lr 0.001). No own grid: the
   control must differ from A3 in the labels only.
3. **Seeds 100, 101, 102**, paired with A3's final seeds: the seed sets the initialisation, the batch order,
   the masking and the permutation.
4. **Gate:** computed and reported, but not a stop rule. A model trained without identity is expected to fail
   it; the gate's job (catching broken training before CMU numbers) does not apply to a control.
5. **Comparisons,** each with decision 007's seed rules: shuffled − A0 (P10; sd_seed the larger of the two
   arms') and A3 − shuffled (sd_seed the larger of the two). Zero-shot shuffled is scored too (descriptive).
   Per-fold paired intervals as in entry "d7-intervals".
6. **Reading the outcome** (decision 007): A3 > shuffled and shuffled ≈ A0: the gain comes from learning who is
   who. A3 ≈ shuffled > A0: the gain comes from pre-training without identity signal.

## Predictions (written before the run)

- **P10 (decision 007)** stands: shuffled does not beat A0 (inconclusive or worse).
- **P22:** A3 − shuffled is real. Reason: zero-shot A3 already separates people as well as A0 does (0.8420
  against 0.8450) and passes the gate by about 0.16 AUC, which needs identity labels.
- **P23:** the shuffled pre-training does not pass the gate margin on either source (under 0.05 over random
  weights).

## Risk

E1's label control (entry "linear-shuffled") found most of WCCN's gain without labels, so a large label-free
share here would not be absurd. If P10 fails, the report must not say "A3 learned identity from external data".

## Result (2026-12-06, `docs/experiments.md`, entry "d7-shuffled")

- Shuffled − A0: +0.0281 (threshold 0.0230), 10/10 folds, 3/3 seed pairings: **real. P10 failed.**
- A3 − shuffled: +0.0196 (threshold 0.0123), 10/10 folds, 3/3 seed pairings: **real. P22 held.**
- Gate: every shuffled pre-training ends below its random weights on both sources. **P23 held.**
- Outcome: A3 > shuffled > A0, between decision 007's two readings. Of A3's +0.0477 over A0, +0.0196 needs
  identity labels and +0.0281 does not. The label-free share includes recipe differences the control shares
  with A3: the external scaler and A3's fine-tuning configuration. This record does not separate them.
- What this record changes: nothing in decision 007's arms or rule. The report states the split above and
  does not credit the whole gain to identity.
