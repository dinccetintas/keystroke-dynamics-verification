# Keystroke verifier

Can a person be recognised from the rhythm of typing one password, when the system has never seen that
person before? I answer that on the CMU Keystroke Dynamics Benchmark (51 people, each typing `.tie5Roanl` 400
times over 8 sessions), end to end: public data acquisition, a parser from raw key events, an embedding, a per-user
verifier and an evaluation protected against leakage. I made every choice on development people and scored the
17 evaluation people once, after the system was frozen and tagged in git (`pre-eval-freeze`).

**Report (4 pages, PDF): [`docs/report/report.pdf`](docs/report/report.pdf)**, with its source in
[`docs/report/report.md`](docs/report/report.md).

<img src="docs/report/figures/roc.svg" alt="ROC curves of the baseline and the final model on the 17 evaluation people" width="100%">

*ROC curves of the two delivered `scores.csv` files on the 17 evaluation people (left: 10 enrolment attempts;
right: 200). Dashed lines: the brief's usability (95% genuine accepted) and security (1% impostors accepted)
points.*

**Quick start.**

```bash
git clone https://github.com/dinccetintas/keystroke-dynamics-verification.git && cd keystroke-dynamics-verification
make reproduce        # about 3 minutes: rebuilds both scores.csv files and checks them byte for byte
uv run python evaluate.py outputs/scores/final_scores.csv      # the brief's scorer
```

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.13 and the locked dependencies. No GPU.

**Reading path.**
1. The report PDF above.
2. The Results section below, then `docs/decisions/019-eval-freeze.md` for the frozen system and its one run.
3. `docs/decisions/` for the reasoning behind a specific choice; `docs/experiments.md` for every run.

The rest of this README: **Results**, **Methodology** (how decisions were made and why the numbers can be
trusted) and **Reproducing the results** (every step, in the order it was produced).

## Results

The test subjects are the 17 evaluation people. A verifier is built for each person from their first `k` attempts
(k = 10: session 1 only; k = 200: sessions 1-4). It then scores 200 of their later attempts (sessions 5-8) and
640 attempts by the other 16 people. The numbers below are the pooled view: one global threshold across all
subjects, the brief's primary number. Brackets hold 95% intervals from a subject-block bootstrap (2,000
resamples of the 17 people).

| System | k | AUC | FPR @ TPR 95% | FNR @ TNR 99% | EER |
| --- | --- | --- | --- | --- | --- |
| Scaled Manhattan (required baseline) | 10 | 0.776 [0.687, 0.861] | 0.566 | 0.994 | 0.287 |
| Scaled Manhattan (required baseline) | 200 | 0.900 [0.850, 0.938] | 0.413 | 0.750 | 0.180 |
| **E1 + V1b (final system)** | 10 | **0.845 [0.766, 0.907]** | 0.599 | 0.881 | 0.233 |
| **E1 + V1b (final system)** | 200 | **0.951 [0.923, 0.971]** | 0.231 | 0.493 | 0.121 |
| A3: GRU pre-trained on Part 1 data (3 seeds) | 200 | 0.943 (seed range 0.938-0.952) | 0.287 | 0.574 | 0.128 |
| A0: the same GRU, CMU only (5 seeds) | 200 | 0.896 (seed range 0.887-0.906) | 0.452 | 0.705 | 0.188 |

**The final system** has two parts:
- **E1, the embedding.** The 19 hold and flight timings of an attempt (Enter excluded) are clipped and standardised per position, then
  whitened with within-class covariance normalisation (WCCN), learned from the 34 development people.
- **V1b, the verifier.** The score is minus the distance from the test attempt to the nearest enrolment
  attempt, with every attempt first scaled to unit length.

The system has no neural network and needs no external data.

**What the evidence supports:**

1. **It beats the baseline on new people at both enrolment sizes.** The difference is +0.070 AUC [+0.004,
   +0.144] at k = 10 and +0.051 [+0.028, +0.080] at k = 200. At 1% false accepts it blocks 26 points fewer genuine
   attempts at k = 200. With only 10 enrolment attempts the gain is barely clear of zero.
2. **External typing data helps a neural encoder but does not beat the simple model.** Pre-training a GRU on
   15,462 Aalto and 124 CA-159 typists lifts it by +0.047 to +0.071 AUC on evaluation people, about level with
   E1. So the simpler model was kept.
3. **Most of the embedding's gain needs no identity labels.** WCCN fitted with shuffled labels keeps most of its
   gain over the same inputs. Removing each attempt's overall speed (the unit-length step) is worth 0.12 AUC.
4. **The usability threshold drifts and the security threshold transfers.** Both thresholds were frozen from
   development folds. At the 1%-false-accept threshold the realised rate was 0.56-0.67%. At the 95%-genuine
   threshold only 91.5-92.3% of genuine attempts were accepted. In production, thresholds need recalibrating on
   each new population.
5. **Missing timings are the weak point.** With half the timings missing, the final system (0.784) falls below
   the baseline (0.802). Filling a gap with the population mean pulls an attempt away from its owner.
6. **A few subjects carry most of the errors, and they are the fastest typists.** At k = 200, Spearman's
   correlation between a subject's AUC and their typing time is +0.78. This analysis is post hoc and
   descriptive. Those few subjects are why the intervals are wide.

Four predictions were written before the evaluation run (decision 019):
- PE1 held: AUC in the predicted range, above the baseline.
- PE2 half held: the security threshold transferred; the usability threshold did not.
- PE3 missed in two of three parts: robustness.
- PE4 held: A3 above A0 and below the final system.

The misses are reported as they happened, and nothing was re-tuned.

## Methodology

### 1. Guarding the test set before writing any model

- **A fixed split.** Subject IDs are sorted as strings and numbered from 0. Every position with
  `position % 3 == 2` is an evaluation subject (17); the rest are development subjects (34).
  The rule lives in one function (`src/keystroke/data/splits.py`).
- **A lock in code.** The CMU loader returns development subjects only. It returns evaluation subjects only once a
  freeze record is committed and the git tag `pre-eval-freeze` points at it (decision 004). The evaluation run also
  refuses if any code differs from the tag. So the evaluation can only run on the system exactly as it was frozen.
- **Rules that cover every fitted quantity.** EDA, data-card statistics, parser thresholds, normalisation cohorts,
  background people and operating thresholds come from development subjects or external data only.
- **The scorer is the brief's own.** `evaluate.py` is a byte-for-byte copy of the brief's reference scorer and is
  never edited.

### 2. Development cross-validation that mimics the evaluation

There are five repetitions of a random 17/17 split of the 34 development people, which gives 10 folds. Each fold
trains on one half and scores the other half exactly as the evaluation is scored: same enrolment sets, same
genuine and impostor attempts, same scorer. The validation half is treated as if it were the evaluation set.
For example, a normalisation cohort or a background set may only come from the training half (decision 001).

### 3. Deciding when a difference is real

Model choices are made on pooled AUC, averaged over the two enrolment sizes. A change is accepted only if both
hold:
- it improves pooled AUC by more than **0.011**;
- it improves it in at least **8 of 10 folds**.

EER and FNR@TNR99 may veto a change (decision 002). The threshold of 0.011 is not a convention. It comes from an
**A/A test**: the baseline compared with itself under resampled enrolment, 200 times. Three times the standard
deviation of the chance difference is 0.011.

A smaller difference is reported as **inconclusive**, not as a gain. Comparisons near the bar get their own A/A
test; for V1b against V0 the bar was 0.007. Comparisons between GRU encoders use the spread between seeds instead.
Intervals come from a subject-block bootstrap: a resampled subject brings all of their rows, so impostor
attempts stay in.

### 4. Pre-registration: the prediction is written before the run

Each experiment has a decision record in `docs/decisions/`, written before the code ran. It holds:
- the question;
- a hypothesis with a numerical prediction;
- the options;
- the cheapest experiment that could tell them apart.

The result is appended afterwards, next to the prediction, including the misses. Many predictions failed, and the
records say so.

`docs/experiments.md` logs every configuration ever run on development data, with its command and commit. Nothing
is deleted from it.

### 5. One change at a time

The system was built as a ladder. Each rung changes one thing and is compared with the rung below it, using the
rule above:

| Phase (brief part) | Question | Decided | Records |
| --- | --- | --- | --- |
| 1: protocol, baseline, data | How do we evaluate without leakage? Does the baseline match the literature? Which external data, parsed how? | The protocol, the selection rule, the A/A bar. The baseline reproduces Killourhy & Maxion's EER: 0.091 vs the published 0.096. Aalto 136M and CA-159 as Part 1 data. A parser that handles overlaps, modifiers, lost events and auto-repeat | 001-007 |
| 2: embedding | Which representation of an attempt separates people best? Does external data help? | Inputs: 19 timings, clipped. E1 (WCCN) beats the baseline by +0.049 (10/10 folds). A GRU on CMU alone does not beat the baseline. Pre-training on Aalto and CA-159 gains +0.048 over it but ties with E1 (shuffled-label control, attribution by source and dose). Robustness to missing and noisy timings | 008-017 |
| 3: verifier | Given E1, how should an attempt be scored against a template? | Nearest enrolment attempt (V1b) over mean distance (V0), centroid (V1a), shrunk per-person scaling (V2), two-class logistic regression (V3) and Z/T/S normalisation. Thresholds: medians of the 10 folds | 018 |
| 4: evaluation | How does the frozen system do on 17 new people? | One run after the freeze tag. Predictions PE1-PE4 checked. Per-subject analysis | 019 |

### 6. Freeze, then exactly one evaluation run

The final recipe was written in decision 019 and in `configs/eval_freeze.yaml`. The freeze fixes:
- the verifier and the thresholds;
- the bootstrap seed;
- the robustness grid;
- the models to score;
- the sha256 of the pre-trained checkpoints.

The predictions PE1-PE4 were written at the same time. The record was committed and tagged `pre-eval-freeze` in
the development repository (commit `f0e5d15`). This public repository is a single-commit snapshot of that work: here
the tag marks the snapshot, whose `src/`, `configs/`, `evaluate.py`, `pyproject.toml` and `uv.lock` are identical to
the frozen commit; `scripts/` only adds three post-evaluation files (the per-subject analysis and the report
figures). Before that, a dress rehearsal ran the same code on a development fold and matched the
saved scores exactly. The evaluation ran once, and nothing was changed afterwards.

### 7. Data and parser (Part 1)

There are three sources and one representation. CMU is the target. Aalto 136M (desktop) and CA-159 are the Part 1
data (decision 005). Each has a one-page data card in `docs/data_cards/`. Other datasets that were found, and why
they were not used, are listed in `docs/dataset_survey.md`.

A unit (a CMU attempt, an Aalto sentence, a CA-159 session) becomes one or more segments. A segment is a list of
keystrokes `(key, shifted, hold, flight, t_press)`:
- `hold` = release − press;
- `flight` = press − previous release.

Both are in seconds. A timing that cannot be trusted becomes NaN; it is never invented. A CMU row becomes one
11-keystroke segment, and converts back to the same 31 features (tested). The parser is
`src/keystroke/data/keystrokes.py`; decision 006 has the rules and `tests/test_keystrokes.py` the tests:

| Case | What the parser does |
| --- | --- |
| Overlapping keys | Kept: flight is negative. Presses and releases are paired per physical key, first in, first out. |
| Modifiers | Shift and AltGraph set `shifted` on the keys pressed while they are down. Control, Alt or Meta plus a key is a shortcut: that key is removed and the segment split. |
| Missing events | A release with no press is dropped. A press with no release keeps its key; its hold and the next flight become NaN. |
| Auto-repeat and implausible timings | A repeated press of a key already down is ignored. A hold over 0.5 s becomes NaN. A pause over 5 s splits the segment. Backspace removes the keystroke it deleted. |
| Missing or wrong key labels | Aalto keys come from the JavaScript keycode. Unknown codes become `UNK`, with their timing kept. |

Every rule increments a counter, and the data cards report the counts. CMU rows are never filtered.

## Reproducing the results

### One command

```bash
make reproduce
```

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 and the locked dependencies). It downloads the CMU
file, fits the frozen baseline and final system on the 34 development people, scores the 17 evaluation people and
writes `outputs/reproduce/`. It then checks that both `scores.csv` deliverables and the nine evaluation tables of the
two systems are byte-identical to the committed ones (`11 of 11 files identical`). Runtime: about 3 minutes on 4
CPU cores, plus the download. Score a file with the brief's scorer: `uv run python evaluate.py
outputs/scores/final_scores.csv` (or `baseline_scores.csv`).

The GRU rows (A0, A3: results with and without Part 1 data) need the 1.6 GB Aalto download and the pre-trained
checkpoints, so they are not part of the one command. The full path, step by step, follows.

### Full reproduction

The commands below rebuild every number in this README and in the report. Run them from a fresh clone, in this
order.

**Verification status.** On 2026-12-08 the **headline path** (the steps listed in the verification table: from
steps 0-4, the commands every result of the final system depends on) was re-run from a fresh clone of `main` on a 4-core Linux machine with no GPU. The results are in the verification table
at the end of this section. The long Phase 2 training runs (step 2, option b) were not re-run for this check. Their
commands come from `docs/experiments.md`, where each entry records the command and commit that produced it, and
several of those scripts stop unless they reproduce the saved results exactly.

### Requirements

- Linux or macOS, `git`, [uv](https://docs.astral.sh/uv/). uv installs Python 3.13 and the locked dependencies
  from `uv.lock`.
- About 6 GB of free disk (the Aalto download is 1.6 GB).
- No GPU. Runtimes below were measured on 4 CPU cores.

### Step 0: environment, data, tests (about 5 minutes)

```bash
git clone https://github.com/dinccetintas/keystroke-dynamics-verification.git
```
```bash
cd keystroke-dynamics-verification
```
```bash
make setup
```
```bash
make data
```
```bash
make data-external
```
```bash
make parse-external
```
```bash
(cd data && sha256sum -c checksums.sha256)
```
```bash
make test
```

What these do:
- `make data` downloads CMU and checks its published MD5.
- `make data-external` downloads Aalto 136M (1.6 GB) and CA-159; every download is checked against
  `data/checksums.sha256` and refused on mismatch.
- `make parse-external` parses CA-159 and a seeded 20,000 Aalto participants into `data/processed/`. The selected
  user IDs are committed (`data/*_user_ids.txt`), and the parser refuses a different selection.

Raw and parsed data are never committed. `make test` runs 398 tests (about 2 minutes): parser edge cases, protocol
invariants, the split rule, leakage checks and the freeze lock.

### How to check a reproduced number

Most experiment scripts append their result as a new entry at the end of `docs/experiments.md`. After a run,
`git diff docs/experiments.md` shows the new entry. Compare it with the original entry of the same name; the
numbers should be identical. Some original entries end with notes written by hand after the run: predictions
checked, consequences, audits. The script does not write those, so a reproduced entry is shorter. Then run
`git checkout docs/experiments.md` to drop the duplicate. Scripts that write elsewhere are noted in the tables.

### Step 1: protocol and baseline (Phase 1)

| Command | Reproduces | Expected |
| --- | --- | --- |
| `make dev-baseline` | Baseline on the 10 development folds (entry `baseline`) | Pooled AUC 0.7924 (k = 10), 0.9150 (k = 200) |
| `uv run python scripts/km_check.py` | Baseline under Killourhy & Maxion's own protocol (decision 001) | Mean per-subject EER 0.091 (published 0.096), the four detectors in the published order |
| `uv run python scripts/aa_test.py --pairs 200 --no-bootstrap` | The A/A noise floor (entry `A/A`, 2026-12-04) | AUC: 3 × sd rounded up = 0.011 |
| `uv run python scripts/feature_ablation.py --name enter --drop H.Return DD.l.Return UD.l.Return` | Entry `ablation-enter` | As logged |

### Step 2: embedding (Phase 2)

**Without learning or external data:**

| Command | Reproduces | Expected |
| --- | --- | --- |
| `uv run python scripts/transform_ablation.py` | Input transform (entry `transform`) | As logged |
| `uv run python scripts/control_by_type.py` | Per-type scaling control (entry `control-by-type`) | As logged |
| `uv run python scripts/linear_embedding.py` | **E1 (WCCN) and E1b (LDA)** (entry `linear`) | E1 pooled AUC 0.8607 (k = 10), 0.9436 (k = 200) |
| `uv run python scripts/linear_shuffled.py` | WCCN with shuffled labels (entry `linear-shuffled`) | As logged |

**GRU encoders and external data.** Everything in Phase 3 and 4 that uses the GRU needs the D7 outputs in
`outputs/d7/`: pre-trained checkpoints, per-fold runs and scores. There are two ways to get them.

- **(a) Restore them (recommended, about 1 minute).** The exact files from the original runs are kept on the branch
  `model-checkpoints`. The evaluation checks the three A3 checkpoints against the sha256 in the freeze record, so
  this is the way to reproduce the A3 rows exactly.

  ```bash
  mkdir -p outputs/d7 && git fetch origin model-checkpoints && git --work-tree=outputs/d7 checkout FETCH_HEAD -- . && git reset -q
  ```

- **(b) Retrain them (about 7-8 hours in total on 4 cores, not re-run for this check).** Run in this order. Runs that
  take longer than 2 hours resume where they stopped when started again. Bit-identical weights are only
  expected on the same CPU and library build: the training is seeded and was deterministic on the original
  machine, but floating-point results can differ across CPUs. If `a3_seed10{0,1,2}.pt` do not match the frozen
  sha256, the evaluation refuses to score A3; use option (a) for that step.

  | Order | Command | Entry | Runtime (logged) | Notes |
  | --- | --- | --- | --- | --- |
  | 1 | `uv run python scripts/gru_grid.py` | `gru-grid` | about 4 min | CMU only |
  | 2 | `uv run python scripts/pilot.py` | `pilot` | about 20 min | needs the external data |
  | 3 | `uv run python scripts/k_experiment.py` | `d5b` | 38 min | resumes |
  | 4 | `uv run python scripts/d7_runs.py` | `d7` | pre-training ~2 min per seed, then 36 min | writes `outputs/d7/` |
  | 5 | `uv run python scripts/d7_intervals.py` | `d7-intervals` | 22 + 18 min | re-runs 58 fine-tunes and **stops unless they reproduce step 4 exactly** |
  | 6 | `uv run python scripts/d7_shuffled.py` | `d7-shuffled` | part of ~3.5 h for 4-7 | shuffled-label control |
  | 7 | `uv run python scripts/d7_attribution.py` | `d7-attribution` | 113 min | resumes; A1, A2 and dose-response |
  | 8 | `uv run python scripts/encoder_choice.py` | `encoder-choice` | minutes, no training | stops unless E1 reproduces entry `linear` |
  | 9 | `uv run python scripts/c_minus_b.py` | `cb` | 13 min | stops unless A0 seed 100 reproduces |
  | 10 | `uv run python scripts/d8_robustness.py` | `d8` | about 2.5 h over several calls | resumes; stops unless the clean results reproduce |
  | 11 | `uv run python scripts/d9_figure.py` | `d9` (second entry) | seconds | rewrites `docs/report/figures/d9_distances.svg` |

  The entry `cost` (training time per step) was measured with a script that was kept outside the repository. Its
  numbers are not reproducible from here. The first of the two `d9` entries was made by a version of the
  script that was fixed later; the second entry is the one that stands.

### Step 3: verifier (Phase 3)

| Command | Reproduces | Runtime | Expected |
| --- | --- | --- | --- |
| `uv run python scripts/verifier_aa.py V1b V0 --pairs 200` | The A/A bar for V1b against V0 (entry `p3-aa`), written to `outputs/p3/aa_thresholds.json` | 19 min | 0.007 |
| `make verifier-ladder` | The verifier ladder (entry `p3-ladder`). **Run `verifier_aa.py` first:** without its threshold the ladder stops with exit code 2 at the V1b − V0 comparison. Writes `outputs/p3/ladder_entry.md` (add `--log` to the script to append to the log) | 4 min | V1b pooled AUC 0.8603 (k = 10), 0.9664 (k = 200); chosen verifier V1b |
| `uv run python scripts/verifier_intervals.py` | Paired intervals for the ladder (entry `p3-intervals`) | about 80 min | As logged |
| `make dev-thresholds` | The operating thresholds, written to `configs/thresholds.json` | seconds | `git diff configs/thresholds.json` is empty |
| `make rehearsal` | Dress rehearsal of the evaluation on development fold 0 (needs the D7 outputs from step 2) | 14 min | Exit 0. Every check passes: the baseline and final scores equal the ladder's, and the A0 and A3 scores equal D7's |

### Step 4: the evaluation (Phase 4)

The evaluation refuses to run if the locked code differs from the `pre-eval-freeze` tag. In this snapshot the tag
is the current commit, so it runs directly once the checkpoints are restored (step 2, option a):

```bash
make eval
```

`make eval` takes 14-20 minutes. It writes everything to `outputs/eval/`:
- the scores of the baseline, the final system, A0 (5 seeds) and A3 (3 seeds);
- metric tables, bootstrap intervals, per-subject results;
- realised rates at the frozen thresholds;
- the robustness grid;
- `summary.json`.

Then run the post-hoc per-subject analysis:

```bash
uv run python scripts/eval_subject_analysis.py
```

**Check the reproduction against the committed results.** Every file below should be identical, except
`summary.json`, which records the commit the run started from:

```bash
for f in baseline final; do cmp outputs/eval/${f}_scores.csv outputs/scores/${f}_scores.csv && echo "same $f"; done
```
```bash
for t in docs/report/tables/*; do cmp "$t" "outputs/eval/$(basename "$t")" && echo "same $(basename "$t")"; done
```
```bash
uv run python evaluate.py outputs/scores/final_scores.csv
```

The deliverables `outputs/scores/{baseline,final}_scores.csv` are the brief's `scores.csv` files (28,560 rows each).
They and the tables in `docs/report/tables/` were copied from `outputs/eval/` after the original run. The
reference scorer prints, for the final system, pooled AUC 0.8453 at k = 10 and 0.9512 at k = 200; for the
baseline, 0.7755 and 0.8999.

The report's other figures are drawn from these committed tables and the logged development means, with no model
fitted: `uv run python scripts/report_figures.py` (seconds) rewrites `docs/report/figures/*.svg` except
`d9_distances.svg`.

### Verification table (re-run on 2026-12-08 from a fresh clone)

Fresh clone of `main` at `6035f6e`; the README changes made since touch no code. 4 CPU
cores, no GPU, Python 3.13.18. The headline path took 67 minutes in total.

| Step | Command | Time | Outcome |
| --- | --- | --- | --- |
| 0 | `make setup` (uv cache warm), `make data data-external parse-external`, checksums | 3.4 min | All three downloads pass their checksums |
| 0 | `make test` | 2.4 min | 398 passed |
| 1 | `make dev-baseline` | 1 min | Entry `baseline` reproduced exactly |
| 1 | `km_check.py` | 2 s | Decision 001's table reproduced exactly (scaled Manhattan EER 0.0912 / 0.0911) |
| 1 | `aa_test.py --pairs 200 --no-bootstrap` | 6.4 min | Entry `A/A` reproduced exactly; bar 0.011 |
| 2 | `linear_embedding.py` | 3.1 min | Entry `linear` reproduced exactly (E1 0.8607 / 0.9436) |
| 2 | Restore D7 outputs, option (a) | 1 s | — |
| 3 | `verifier_aa.py V1b V0 --pairs 200` | 19 min | Bar 0.007, as recorded |
| 3 | `make verifier-ladder` | 4.2 min | All 93 table and verdict lines of entry `p3-ladder` reproduced verbatim; V1b chosen |
| 3 | `make dev-thresholds` | 2 s | `configs/thresholds.json` byte-identical |
| 3 | `make rehearsal` | 14 min | Exit 0; all 10 equality checks pass |
| 4 | `make eval` at `pre-eval-freeze` | 14 min | Exit 0 |
| 4 | `eval_subject_analysis.py` | 1 s | `subject_analysis.csv` identical |
| 4 | Comparison | 3 s | Both `scores.csv` deliverables and 38 of 39 tables in `docs/report/tables/` are byte-identical. `summary.json` differs only in the `commit` field: the original run started from `5389c91` (the tag plus working notes) and this one from the tag `f0e5d15` |

Not re-run for this check: `feature_ablation.py`, `transform_ablation.py`, `control_by_type.py`,
`linear_shuffled.py`, `verifier_intervals.py` and every GRU training run in step 2, option (b).
The evaluation was re-run once as a reproduction check of the frozen code, not as a second
evaluation. Nothing was selected or changed on its numbers.

### Determinism

Everything is seeded: the development halves (`configs/dev_cv_splits.json`), the external-data selection, the
bootstrap (seed 2029) and every training run. On the same machine and library versions, repeated runs reproduced
saved scores exactly; several scripts check this and stop otherwise. On another CPU, the linear system and the
baseline reproduce to floating-point precision. GRU training may differ in the last digits, which is why the A3
checkpoints are restored rather than retrained for the evaluation.

## Repository layout

| Path | Contents |
| --- | --- |
| `evaluate.py` | The brief's reference scorer, byte for byte. |
| `src/keystroke/` | Library code: data loading and the split, parser, protocol, metrics and bootstrap, encoders, verifiers, the freeze lock. |
| `scripts/` | One script per experiment; each entry in `docs/experiments.md` names the command that produced it. |
| `tests/` | Parser edge cases, protocol invariants, leakage checks, the freeze lock. |
| `configs/` | Development folds, inner split, thresholds, the freeze record (`eval_freeze.yaml`). |
| `docs/decisions/` | One record per decision: question, hypothesis and prediction, options, evidence, result. |
| `docs/experiments.md` | Every configuration run on development data, with its command and commit. Append-only. |
| `docs/data_cards/` | One page per dataset. |
| `docs/report/` | The report, its figures (`figures/`, drawn by `scripts/report_figures.py` and `scripts/d9_figure.py`) and every evaluation table (`tables/`). |
| `outputs/scores/` | The brief's `scores.csv` deliverables: `baseline_scores.csv` and `final_scores.csv`. |
| `data/` | Not committed. Only checksums and the selected external user IDs are tracked. |

`make submission` builds the submission zip from `HEAD`; working notes are excluded.
