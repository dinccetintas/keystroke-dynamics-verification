# 016 — The C − B pooling test, as decision 010 fixes it

- **Date:** 2026-12-06
- **Status:** accepted (2026-12-06), before any B run. Readings of decision 010. None
  changes decision 010's arms, rule or prediction.
- **Phase:** encoder

## Why now

Decision 010 proposed, and the author accepted, a test of its one pooling choice without keystroke evidence: does the
standard deviation over the window's 10 GRU outputs (C) carry identity beyond their mean (B)? It was to run after the
D6 pilot froze the step count, "with C's tuned configuration for both arms", 5 seeds paired by index × 10 folds,
decision 007's seed rules and decision 002's threshold. D7 is complete; this record fixes what decision 010 leaves
open.

## Options (how to carry it out)

| Option | For | Against |
| --- | --- | --- |
| **A. On A0, as decision 010 wrote it (chosen)** | Pre-registered; C's runs already exist (A0's final runs), so only B is trained: 50 fine-tunes, about 15 minutes | Low power: A0's seed sd (0.0077) puts the threshold near 0.023, so only a large difference can be called real |
| B. On A3, the better GRU | Lower seed sd (0.0041, threshold about 0.012); the GRU a reader cares about | Pooling sits inside pre-training too, so 3 new pre-trainings and 30 fine-tunes; not what decision 010 fixed, so post-hoc |
| C. Do not run | Decision 015 may carry E1, so the result cannot change the final system | Leaves the one untested GRU choice untested; the brief asks for choices "tested with ablations" |

## Readings

1. **Arm C is A0's saved final runs** (entry "d7": seeds 100-104, 500 steps, lr 0.0003, P = 12, K = 4, training-time
   masking, per-fold CMU scaler). Before B runs, one of them (seed 100, fold r0h0) is re-run and must reproduce its
   saved metrics exactly; otherwise the script stops.
2. **Arm B** is the same recipe with mean-only pooling: one linear layer from 128 to 64 (`GRUEncoder(pooling="mean")`).
   With the same seed, B and C see the same batches and masks and start from the same key-embedding and GRU weights
   (tested); only the pooling and the projection differ. This is decision 010's "only the pooling changes".
3. **Decision:** B − C under decision 007's seed rules, sd_seed the larger of the two arms'. B replaces C only if B −
   C is real; otherwise C stays (decision 010). C − B is also reported, with per-k fold signs (decision 002, rule 5)
   and per-fold paired subject-bootstrap intervals of B − C (as entry "d7-intervals").
4. **What the result can change.** The GRU of the ablation ladder and D8's GRU arm (decision 008, item 5), not the
   carried encoder if decision 015 carries E1. If B replaced C, A3 and the other external arms would not be re-run:
   decision 007 forbids re-running with new settings after a result. The report would state it.
5. **Kept for D8.** B's weights and scores are saved per run (`outputs/cb/`, not committed; deterministic, about 15
   minutes to recompute), so D8 can score B with missing timings without retraining (decision 010, "Link to D8").
   Whether D8 does so is D8's decision.

## Predictions (written before the run)

- **Decision 010's prediction stands:** inconclusive; point estimate C − B in [0, +0.01].
- **P31:** B's seed sd is of the same order as C's (0.004-0.012), so the threshold stays between 0.023 and 0.036.
- **P32:** per k, C − B is no larger at k = 10 than at k = 200 (the standard deviation of 10 outputs is a noisy
  summary, and a 10-attempt template averages less of that noise away).

## Result (2026-12-06, `docs/experiments.md`, entry "cb", commit `b26a851`)

C reproduced exactly; 50 B runs, 13 minutes. sd_seed: B 0.0071, C 0.0077; threshold 0.0230.

| Comparison (pooled AUC, 10-fold mean over k) | Difference | Folds positive | Seed pairings | k = 10 | k = 200 | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| B − C (the decision) | −0.0166 | 0 / 10 | 0 / 5 | −0.0161 | −0.0170 | inconclusive |
| C − B (reported) | +0.0166 | 10 / 10 | 5 / 5 | +0.0161 | +0.0170 | inconclusive (rule 1 fails: below 0.0230) |

Paired intervals of B − C (50 per k), AUC: k = 10 mean [−0.045, +0.012], 14 below zero; k = 200 [−0.032, −0.004],
33 below zero. B is also worse on both guardrails (EER +0.0145, FNR@TNR99 +0.0467).

- **Decision: C stays** (B is not really better; decision 010's rule).
- **Decision 010's prediction failed in its number:** the verdict was inconclusive as predicted, but the point
  estimate (+0.0166) lies above the predicted [0, +0.01]. **P31 held** (B's sd 0.0071, threshold 0.0230). **P32
  held**, narrowly (k = 10 +0.0161 against k = 200 +0.0170).
- **Reading.** Every fold and every seed pairing favours C, and most k = 200 intervals exclude zero, but the
  difference is below a threshold built from one seed's spread (decision 007's deliberately conservative rule).
  The report says: "C − B is inconclusive by the pre-registered rule; its direction is consistent (10/10 folds,
  5/5 seeds), so the standard deviation over the window likely carries some identity on CMU." It does not say
  "the standard deviation helps" as a finding. This is the low-power case this record named before the run.

## Sources

- Decision 010 ("Proposed follow-up experiment: C − B"; choice 1 and its sources, Okabe et al. arXiv 1803.10963).
- Decisions 002, 007 (seed rules), 008 (item 5), 012 (reading 4), 015.
- `docs/experiments.md`: entries "d7", "d7-intervals".
