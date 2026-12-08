"""Post-hoc control for E1: WCCN fitted with the training subjects' labels shuffled.

Decision 008, item 9 (post-hoc control, prediction written before the run). Per fold, the
training attempts' subject labels are permuted with ``default_rng(0)``; WCCN is then fitted as
usual, so W approaches the total covariance (close to PCA whitening). Compared with WCCN on the
true labels and with the per-position no-learning row, by decision 002's rule. Deterministic.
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
from linear_embedding import per_k_signs  # noqa: E402
from transform_ablation import describe, features  # noqa: E402

from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, compare_arms  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, score_fold, training_rows  # noqa: E402
from keystroke.models.inputs import Standardiser  # noqa: E402
from keystroke.models.linear import fit_wccn  # noqa: E402

SHUFFLE_SEED = 0
ARMS = ("control (per position)", "E1 WCCN", "WCCN, shuffled labels")


def main() -> None:
    """Score three arms on every fold, compare, print and log."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    metrics = {arm: [] for arm in ARMS}
    for fold in fold_list:
        train = training_rows(table, fold)
        tag = {"repeat": fold.repeat, "half": fold.half}
        raw = train[TIMING_COLUMNS].to_numpy()
        scaler = Standardiser.fit(features(raw, log=False))
        x = scaler.apply(features(raw, log=False))
        y = train["subject"].to_numpy()
        shuffled = np.random.default_rng(SHUFFLE_SEED).permutation(y)

        def inputs(rows: np.ndarray, s: Standardiser = scaler) -> np.ndarray:
            return s.apply(features(rows, log=False))

        true_wccn, shuffled_wccn = fit_wccn(x, y), fit_wccn(x, shuffled)
        transforms = {
            "control (per position)": inputs,
            "E1 WCCN": lambda r, e=true_wccn, f=inputs: e.apply(f(r)),
            "WCCN, shuffled labels": lambda r, e=shuffled_wccn, f=inputs: e.apply(f(r)),
        }
        for arm, transform in transforms.items():
            _, fold_metrics, _ = score_fold(table, fold, transform)
            metrics[arm].append(fold_metrics[fold_metrics["scorer"] == PRIMARY].assign(**tag))

    tables = {arm: pd.concat(rows, ignore_index=True) for arm, rows in metrics.items()}
    lines = [
        f"## linear-shuffled — post-hoc: WCCN with shuffled training labels ({date.today()}, "
        f"commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/linear_shuffled.py`. Decision 008, item 9, post-hoc"
        " control; labels permuted across the training attempts with `default_rng(0)` per fold."
        " Primary scorer.",
        "",
        "| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm, frame in tables.items():
        pooled = frame[frame["view"] == POOLED]
        for k, group in pooled.groupby("enroll_k"):
            cells = [
                f"{group[m].mean():.4f} ({group[m].std():.4f})"
                for m in ("auc", "eer", "fnr@tnr0.99")
            ]
            lines.append(f"| {arm} | {k} | " + " | ".join(cells) + " |")
    lines.append("")
    pairs = [
        ("E1 WCCN minus shuffled", "E1 WCCN", "WCCN, shuffled labels"),
        (
            "shuffled minus control (per position)",
            "WCCN, shuffled labels",
            "control (per position)",
        ),
    ]
    for label, cand, ref in pairs:
        lines.append(describe(label, compare_arms(tables[cand], tables[ref])))
        lines.append(f"  - Per k: {per_k_signs(tables[cand], tables[ref])}.")
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
