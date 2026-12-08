"""Subject-block bootstrap confidence intervals for pooled metrics.

The unit of sampling is the claimed subject, not the row: a subject's 840 test rows share
one template and one typist, so they are not independent, and resampling rows would make
the intervals far too narrow. Each replicate draws as many subjects as the file holds, with
replacement, and takes each drawn subject's rows as one block. Metrics come from the brief's
``evaluate.operating_points`` on the pooled rows of each ``enroll_k``.

Paired differences use the same drawn subjects for both files in every replicate, so a
hard draw of subjects is hard for both detectors and cancels out of the difference.
Intervals are percentile intervals.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from evaluate import operating_points

METRICS = ("auc", "fpr@tpr0.95", "fnr@tnr0.99", "eer")
KEY_COLUMNS = ["subject", "enroll_k", "attempt_subject", "sessionIndex", "rep", "label"]
N_BOOT = 1000
# One half or the evaluation set: 17 subjects, each with 200 genuine + 16 x 40 impostor rows.
GROUP_SIZE = 17
ROWS_PER_SUBJECT = 200 + (GROUP_SIZE - 1) * 40
LEVEL = 0.95


def draw_subjects(subjects: list[str], n_boot: int, seed: int) -> np.ndarray:
    """Return an ``(n_boot, len(subjects))`` array of subjects drawn with replacement."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array(sorted(subjects)), size=(n_boot, len(subjects)), replace=True)


def block_index(scores: pd.DataFrame) -> dict[str, np.ndarray]:
    """Map each subject to the row positions of its block in ``scores``."""
    return scores.groupby("subject").indices


def replicate_index(blocks: dict[str, np.ndarray], drawn: np.ndarray) -> np.ndarray:
    """Concatenate the blocks of the drawn subjects; a subject drawn twice appears twice."""
    return np.concatenate([blocks[subject] for subject in drawn])


def check_one_group(scores: pd.DataFrame) -> None:
    """Refuse score files that are not exactly one 17-subject group.

    Decision 001 computes pooled metrics within one validation half and never across
    halves. Concatenated folds would merge a subject's blocks from different halves, and
    two joined halves would pool across encoders; both are refused here.

    Raises:
        ValueError: wrong number of subjects, or a subject without exactly 840 rows per k.

    """
    n_subjects = scores["subject"].nunique()
    if n_subjects != GROUP_SIZE:
        raise ValueError(f"Expected one group of {GROUP_SIZE} subjects, got {n_subjects}.")
    counts = scores.groupby(["subject", "enroll_k"]).size()
    if (counts != ROWS_PER_SUBJECT).any():
        raise ValueError(f"Each subject needs {ROWS_PER_SUBJECT} rows per enroll_k.")


def _interval(
    files: list[pd.DataFrame],
    statistic: Callable[[list[dict[str, float]]], dict[str, float]],
    n_boot: int,
    seed: int,
    level: float,
) -> pd.DataFrame:
    """Bootstrap ``statistic`` of the files' pooled metrics, per ``enroll_k``."""
    for scores in files:
        check_one_group(scores)
    draws = draw_subjects(list(files[0]["subject"].unique()), n_boot, seed)
    tail = (1 - level) / 2
    rows = []
    for enroll_k in sorted(files[0]["enroll_k"].unique()):
        parts = [f[f["enroll_k"] == enroll_k].reset_index(drop=True) for f in files]
        labels = [p["label"].to_numpy() for p in parts]
        scores = [p["score"].to_numpy() for p in parts]
        blocks = block_index(parts[0])
        estimate = statistic([operating_points(y, s) for y, s in zip(labels, scores, strict=True)])
        replicates = []
        for drawn in draws:
            index = replicate_index(blocks, drawn)
            replicates.append(
                statistic(
                    [
                        operating_points(y[index], s[index])
                        for y, s in zip(labels, scores, strict=True)
                    ]
                )
            )
        for metric in METRICS:
            values = np.array([r[metric] for r in replicates])
            low, high = np.quantile(values, [tail, 1 - tail]) if n_boot else (np.nan, np.nan)
            rows.append((int(enroll_k), metric, estimate[metric], low, high))
    return pd.DataFrame(rows, columns=["enroll_k", "metric", "estimate", "low", "high"])


def bootstrap_ci(
    scores: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0, level: float = LEVEL
) -> pd.DataFrame:
    """Pooled metrics of one score file with subject-block bootstrap intervals."""
    return _interval([scores], lambda m: m[0], n_boot, seed, level)


def paired_difference_ci(
    base: pd.DataFrame,
    other: pd.DataFrame,
    n_boot: int = N_BOOT,
    seed: int = 0,
    level: float = LEVEL,
) -> pd.DataFrame:
    """Pooled metric differences ``other - base`` with paired subject-block intervals.

    ``n_boot=0`` returns the point differences only, with ``low`` and ``high`` missing.

    Raises:
        ValueError: the two files do not hold exactly the same attempts.

    """
    base = base.sort_values(KEY_COLUMNS, ignore_index=True)
    other = other.sort_values(KEY_COLUMNS, ignore_index=True)
    if not base[KEY_COLUMNS].equals(other[KEY_COLUMNS]):
        raise ValueError("Paired score files must hold the same attempts with the same labels.")
    return _interval(
        [base, other],
        lambda m: {metric: m[1][metric] - m[0][metric] for metric in METRICS},
        n_boot,
        seed,
        level,
    )
