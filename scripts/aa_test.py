"""A/A test on development cross-validation: the size of differences that are pure chance.

Both arms are the scaled Manhattan baseline with templates fitted on enrolment rows drawn
with replacement under different seeds (``keystroke.eval.aa``), so their true difference is
zero. For each of ``N_PAIRS`` arm pairs and each of the 10 folds the paired subject-block
bootstrap gives a difference and a 95% interval. Reported per enrolment size and metric:

- coverage: share of intervals that contain 0 (about 0.95 if the bootstrap is right);
- the spread of per-fold differences, and of the 10-fold mean difference across pairs,
  which is the number every later comparison reports.

The headline table (``noise_floor``) gives decision 002's threshold, three times the spread of
the 10-fold mean of the average over ``enroll_k``. ``--no-bootstrap`` skips the intervals
(about 50 times cheaper) when only that spread is needed; coverage is then not measured.

Outputs go to ``outputs/dev/aa/``; the summary is appended to ``docs/experiments.md``.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.aa import noise_floor, resampled_fit  # noqa: E402
from keystroke.eval.bootstrap import METRICS, N_BOOT, paired_difference_ci  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, Fold, folds, load_halves  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402

N_PAIRS = 5
OUT = Path("outputs") / "dev" / "aa"


def run_pair(task: tuple[pd.DataFrame, Fold, int, int, int]) -> pd.DataFrame:
    """Score both arms of one A/A pair on one fold and bootstrap their difference."""
    table, fold, pair, fold_number, n_boot = task
    seed_a, seed_b = (10_000 + 100 * pair + 2 * fold_number + arm for arm in (0, 1))
    arm_a = score_group(table, fold.val, resampled_fit(ScaledManhattan.fit, seed_a))[0]
    arm_b = score_group(table, fold.val, resampled_fit(ScaledManhattan.fit, seed_b))[0]
    result = paired_difference_ci(arm_a, arm_b, n_boot=n_boot, seed=fold_number)
    return result.assign(pair=pair, repeat=fold.repeat, half=fold.half)


def summarise(ci: pd.DataFrame) -> pd.DataFrame:
    """Coverage and spread of A/A differences per enrolment size and metric."""
    ci = ci.assign(covers=(ci["low"] <= 0) & (ci["high"] >= 0), width=ci["high"] - ci["low"])
    fold_mean = ci.groupby(["enroll_k", "metric", "pair"])["estimate"].mean()
    per_cell = ci.groupby(["enroll_k", "metric"])
    summary = pd.DataFrame(
        {
            "coverage": per_cell["covers"].mean(),
            "sd_per_fold_diff": per_cell["estimate"].std(),
            "mean_ci_width": per_cell["width"].mean(),
            "max_abs_10fold_mean_diff": fold_mean.abs().groupby(["enroll_k", "metric"]).max(),
            "sd_10fold_mean_diff": fold_mean.groupby(["enroll_k", "metric"]).std(),
        }
    )
    order = {m: i for i, m in enumerate(METRICS)}
    return summary.sort_index(key=lambda idx: idx.map(order) if idx.name == "metric" else idx)


def main() -> None:
    """Run every pair on every fold, save, print and log the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=int, default=N_PAIRS, help="number of arm pairs")
    parser.add_argument(
        "--no-bootstrap", action="store_true", help="point differences only, no intervals"
    )
    args = parser.parse_args()
    n_boot = 0 if args.no_bootstrap else N_BOOT

    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    tasks = [(table, f, p, i, n_boot) for p in range(args.pairs) for i, f in enumerate(fold_list)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        ci = pd.concat(pool.map(run_pair, tasks), ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.pairs}pairs" + ("_noboot" if args.no_bootstrap else "")
    ci.to_csv(OUT / f"aa_ci_{tag}.csv", index=False)

    floor = noise_floor(ci).reindex(list(METRICS))
    print(floor.round(4).to_string())
    flags = f" --pairs {args.pairs}" + (" --no-bootstrap" if args.no_bootstrap else "")
    intervals = (
        "no intervals (point differences only)"
        if args.no_bootstrap
        else f"paired subject-block bootstrap ({N_BOOT} replicates)"
    )
    lines = [
        f"## A/A — baseline against itself, resampled templates "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        f"- Command: `uv run python scripts/aa_test.py{flags}`. {args.pairs} arm pairs x 10 folds,",
        f"  {intervals}. True difference is zero by construction.",
        "- Decision 002's number: pooled metric, mean over k within a fold, 10-fold mean per pair;",
        "  fold signs read in both directions of each pair.",
        "",
        "| metric | sd of 10-fold mean diff | max abs | 3 x sd, rounded up "
        "| most folds same sign | share reaching 8/10 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for metric, row in floor.iterrows():
        lines.append(
            f"| {metric} | {row['sd_10fold_mean_diff']:.4f} "
            f"| {row['max_abs_10fold_mean_diff']:.4f} | {row['threshold']:.3f} "
            f"| {int(row['most_folds_same_sign'])} / 10 | {row['share_reaching_8_of_10']:.3f} |"
        )
    if not args.no_bootstrap:
        summary = summarise(ci)
        print(summary.round(4).to_string())
        lines += [
            "",
            "| enroll_k | metric | coverage of 0 | sd per-fold diff | mean CI width "
            "| max abs 10-fold mean diff | sd 10-fold mean diff |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for (k, metric), row in summary.iterrows():
            lines.append(
                f"| {k} | {metric} | {row['coverage']:.2f} | {row['sd_per_fold_diff']:.4f} "
                f"| {row['mean_ci_width']:.4f} | {row['max_abs_10fold_mean_diff']:.4f} "
                f"| {row['sd_10fold_mean_diff']:.4f} |"
            )
    with LOG.open("a") as handle:
        handle.write("\n" + "\n".join(lines) + "\n")
    print(f"Appended to {LOG}")


if __name__ == "__main__":
    main()
