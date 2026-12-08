"""Run the scaled Manhattan baseline on development cross-validation (``make dev-baseline``).

For each of the 10 stored folds, the validation half is scored under the brief's protocol,
written to ``outputs/dev/baseline/`` (not committed: reproducible with this command), passed
through the brief's ``evaluate`` and bootstrapped by subject. A summary over folds is printed
and appended to ``docs/experiments.md`` once per commit.
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.bootstrap import bootstrap_ci  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402

NAME = "baseline"
OUT = Path("outputs") / "dev" / NAME
LOG = Path("docs") / "experiments.md"
SUMMARY_METRICS = ["auc", "fpr@tpr0.95", "fnr@tnr0.99", "eer"]


def commit_id() -> str:
    """Short hash of HEAD, marked dirty when the working tree has uncommitted changes."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def summarise(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across folds, per enrolment size and view."""
    grouped = fold_metrics.groupby(["enroll_k", "view"], sort=False)[SUMMARY_METRICS]
    mean, spread = grouped.mean(), grouped.std()
    return mean.combine(
        spread, lambda m, s: m.map("{:.4f}".format) + " (" + s.map("{:.4f}".format) + ")"
    )


def log_entry(summary: pd.DataFrame, ci: pd.DataFrame, floored: int, commit: str) -> str:
    """Markdown section for the experiment log."""
    width = ci.assign(width=ci["high"] - ci["low"]).groupby(["enroll_k", "metric"])["width"].mean()
    lines = [
        f"## {NAME} — scaled Manhattan, raw 31 features ({date.today()}, commit `{commit}`)",
        "",
        "- Command: `make dev-baseline`. Seed of the halves: see `configs/dev_cv_splits.json`.",
        f"- Deviation floor (decision 003) used {floored} times (all folds, templates, features).",
        "",
        "| enroll_k | view | AUC | FPR@TPR95 | FNR@TNR99 | EER |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (k, view), row in summary.iterrows():
        lines.append(f"| {k} | {view} | " + " | ".join(row[m] for m in SUMMARY_METRICS) + " |")
    lines += [
        "",
        "Mean width of the per-fold 95% subject-bootstrap interval (pooled, 1000 replicates):",
        "",
        "| enroll_k | AUC | FPR@TPR95 | FNR@TNR99 | EER |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k in sorted(ci["enroll_k"].unique()):
        lines.append(
            f"| {k} | " + " | ".join(f"{width[(k, m)]:.4f}" for m in SUMMARY_METRICS) + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Score, evaluate and bootstrap every fold; print and log the summary."""
    table = load_cmu()
    development = sorted(table["subject"].unique())
    fold_list = folds(load_halves(SPLITS_PATH, development))
    OUT.mkdir(parents=True, exist_ok=True)

    score_files, metric_rows, floored = [], [], 0
    for fold in fold_list:
        scores, templates = score_group(table, fold.val, ScaledManhattan.fit)
        floored += sum(t.n_floored for t in templates.values())
        path = OUT / f"fold_r{fold.repeat}_h{fold.half}.csv"
        scores.to_csv(path, index=False)
        score_files.append(scores)
        metric_rows.append(evaluate(scores).assign(repeat=fold.repeat, half=fold.half))
        print(f"scored {path} ({len(scores)} rows)")

    with ProcessPoolExecutor(max_workers=4) as pool:
        cis = list(pool.map(bootstrap_ci, score_files))
    ci = pd.concat(
        [c.assign(repeat=f.repeat, half=f.half) for c, f in zip(cis, fold_list, strict=True)]
    )

    fold_metrics = pd.concat(metric_rows, ignore_index=True)
    fold_metrics.to_csv(OUT / "fold_metrics.csv", index=False)
    ci.to_csv(OUT / "bootstrap_ci.csv", index=False)

    summary = summarise(fold_metrics)
    print(summary.to_string())
    commit = commit_id()
    entry = log_entry(summary, ci, floored, commit)
    if f"commit `{commit}`" in LOG.read_text() and not commit.endswith("-dirty"):
        print(f"{LOG} already has an entry for {commit}; not appended.")
    else:
        with LOG.open("a") as handle:
            handle.write("\n" + entry)
        print(f"Appended to {LOG}")


if __name__ == "__main__":
    main()
