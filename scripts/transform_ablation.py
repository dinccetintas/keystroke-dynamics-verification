"""Input transform for the encoder: clip against clip + signed log (decision 008, item 4).

No learning. Each CMU attempt's 19 encoder inputs (10 holds, 9 flights; no Enter) are
transformed, standardised with the fold's training half only, and scored with the Phase 2
primary scorer (mean Euclidean on L2-normalised vectors). The clip arm is also the control
row for the encoder. Decision 002's rule compares the arms; both are also compared with the
baseline. Development subjects only; appended to ``docs/experiments.md``.
"""

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, Comparison, compare_arms  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.models.inputs import (  # noqa: E402
    Standardiser,
    clip_timings,
    cmu_inputs,
    signed_log,
)
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402
from keystroke.verify.embedding import MeanEuclidean, transformed_fit  # noqa: E402

LOG = Path("docs") / "experiments.md"


def features(rows: np.ndarray, log: bool) -> np.ndarray:
    """19 encoder inputs per CMU attempt: clipped, optionally signed-log transformed."""
    hold, flight = clip_timings(*cmu_inputs(rows))
    if log:
        hold, flight = signed_log(hold), signed_log(flight)
    return np.hstack([hold, flight])


def describe(name: str, result: Comparison) -> str:
    """One markdown bullet for a comparison."""
    per_k = ", ".join(f"k = {k}: {d:+.4f}" for k, d in result.per_k.items())
    guards = ", ".join(f"{m} {v:+.4f}" for m, v in result.guardrail_worsening.items())
    return (
        f"- {name}: **{result.mean_difference:+.4f}** pooled AUC (mean over k), positive in "
        f"{result.folds_positive} of {result.n_folds} folds, **{result.verdict}** ({per_k}; "
        f"guardrail worsening: {guards})."
    )


def main() -> None:
    """Score three arms on every fold, compare, print and log."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    metrics = {"baseline": [], "clip": [], "clip+log": []}
    for fold in fold_list:
        assert not set(fold.train) & set(fold.val), "validation subject in the training half"
        train_rows = table[table["subject"].isin(fold.train)][TIMING_COLUMNS].to_numpy()
        tag = {"repeat": fold.repeat, "half": fold.half}
        base, _ = score_group(table, fold.val, ScaledManhattan.fit)
        metrics["baseline"].append(evaluate(base).assign(**tag))
        for name, log in (("clip", False), ("clip+log", True)):
            scaler = Standardiser.fit(features(train_rows, log))

            def transform(rows: np.ndarray, log: bool = log, scaler=scaler) -> np.ndarray:
                return scaler.apply(features(rows, log))

            scores, _ = score_group(table, fold.val, transformed_fit(MeanEuclidean.fit, transform))
            metrics[name].append(evaluate(scores).assign(**tag))

    tables = {name: pd.concat(rows) for name, rows in metrics.items()}
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    lines = [
        f"## transform — encoder inputs without learning: clip vs clip + signed log "
        f"({date.today()}, commit `{commit}`)",
        "",
        "- Command: `uv run python scripts/transform_ablation.py`. 19 inputs (10 holds, 9 flights,"
        " no Enter), standardised on the training half, primary scorer (decision 008).",
        "",
        "| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, frame in tables.items():
        pooled = frame[frame["view"] == POOLED]
        for k, group in pooled.groupby("enroll_k"):
            cells = [
                f"{group[m].mean():.4f} ({group[m].std():.4f})"
                for m in ("auc", "eer", "fnr@tnr0.99")
            ]
            lines.append(f"| {name} | {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        describe(
            "clip+log minus clip (the decision)", compare_arms(tables["clip+log"], tables["clip"])
        ),
        describe("clip minus baseline", compare_arms(tables["clip"], tables["baseline"])),
        describe("clip+log minus baseline", compare_arms(tables["clip+log"], tables["baseline"])),
    ]
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
