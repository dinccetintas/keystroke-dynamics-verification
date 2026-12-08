"""No-learning row with by-type scaling: the encoder's exact input, scored without learning.

Decision 008, item 4 amendment: the encoder standardises holds and flights by type (one mean and
standard deviation each, from the training half's windows). This row applies that scaling to the
19 inputs of every CMU attempt and scores them with the primary scorer, so that from this row to
the encoder only learning changes. It is compared with the per-position control row and the
baseline under decision 002. MAP@R on the validation half is logged for each no-learning row.
Development subjects only; appended to ``docs/experiments.md``.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402
from transform_ablation import describe, features  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, compare_arms  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.retrieval import map_at_r  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.models.inputs import Standardiser  # noqa: E402
from keystroke.models.tensors import TimingScaler  # noqa: E402
from keystroke.models.windows import cmu_windows  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402
from keystroke.verify.embedding import MeanEuclidean, transformed_fit  # noqa: E402


def by_type(scaler: TimingScaler):
    """Clip, then scale holds and flights with one mean and standard deviation each."""

    def transform(rows: np.ndarray) -> np.ndarray:
        x = features(rows, log=False)
        hold = (x[:, :10] - scaler.hold_mean) / scaler.hold_std
        flight = (x[:, 10:] - scaler.flight_mean) / scaler.flight_std
        return np.hstack([hold, flight])

    return transform


def main() -> None:
    """Score three arms on every fold, compare, print and log."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    metrics = {"baseline": [], "control (per position)": [], "control (by type)": []}
    retrieval = {"control (per position)": [], "control (by type)": []}
    for fold in fold_list:
        if set(fold.train) & set(fold.val):
            raise ValueError("A validation subject is in the training half.")
        train = table[table["subject"].isin(fold.train)]
        val = table[table["subject"].isin(fold.val)]
        tag = {"repeat": fold.repeat, "half": fold.half}
        base, _ = score_group(table, fold.val, ScaledManhattan.fit)
        metrics["baseline"].append(evaluate(base).assign(**tag))
        position = Standardiser.fit(features(train[TIMING_COLUMNS].to_numpy(), log=False))
        transforms = {
            "control (per position)": lambda r, s=position: s.apply(features(r, log=False)),
            "control (by type)": by_type(TimingScaler.fit(cmu_windows(train))),
        }
        for name, transform in transforms.items():
            scores, _ = score_group(table, fold.val, transformed_fit(MeanEuclidean.fit, transform))
            metrics[name].append(evaluate(scores).assign(**tag))
            x = transform(val[TIMING_COLUMNS].to_numpy())
            retrieval[name].append(map_at_r(x, val["subject"].to_numpy()))

    tables = {name: pd.concat(rows) for name, rows in metrics.items()}
    lines = [
        f"## control-by-type — the encoder's input scaled by type, no learning "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/control_by_type.py`. 19 inputs (no Enter), clipped;"
        " primary scorer. Decision 008, item 4 amendment.",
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
    lines.append("")
    for name, values in retrieval.items():
        lines.append(f"- MAP@R, {name}: {np.mean(values):.4f} ({np.std(values, ddof=1):.4f}).")
    by_type_row, position_row = tables["control (by type)"], tables["control (per position)"]
    lines += [
        describe("by type minus per position", compare_arms(by_type_row, position_row)),
        describe("by type minus baseline", compare_arms(by_type_row, tables["baseline"])),
    ]
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
