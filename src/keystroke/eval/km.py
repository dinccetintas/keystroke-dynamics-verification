"""Killourhy & Maxion (2009) protocol and EER, for checking our baseline (P1, P2).

Ported from the authors' R script, https://www.cs.cmu.edu/~keystroke/evaluation-script.R.
This is not the brief's protocol: it is used once, to confirm that our data handling and
detector reproduce the published numbers before we trust our own protocol's numbers.

Protocol per subject: template from the first 200 attempts (sessions 1-4), genuine test on
the last 200 (sessions 5-8), impostor test on the first 5 attempts (session 1, reps 1-5)
of every other subject in the table.
"""

import numpy as np
import pandas as pd


def km_rows(table: pd.DataFrame, subject: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(train, user, impostor)`` rows for ``subject`` under the published protocol."""
    own = table["subject"] == subject
    train = table[own & (table["sessionIndex"] <= 4)]
    user = table[own & (table["sessionIndex"] > 4)]
    impostor = table[~own & (table["sessionIndex"] == 1) & (table["rep"] <= 5)]
    return train, user, impostor


def interpolated_eer(user: np.ndarray, impostor: np.ndarray) -> float:
    """Equal-error rate as R's ``calculateEqualError``: interpolated between two ROC points.

    Inputs are **anomaly** scores (higher = more likely an impostor), as in the R script;
    negate this project's scores before calling. Impostors are the positive class.
    Walking the threshold down from +infinity, miss rate falls and false-alarm rate rises,
    so ``miss - false_alarm`` strictly decreases. The EER lies on the segment between the
    last point with ``miss >= false_alarm`` and the next one.
    """
    thresholds = np.unique(np.concatenate([user, impostor]))[::-1]
    sorted_user, sorted_impostor = np.sort(user), np.sort(impostor)
    # Count scores >= each threshold (the R/ROCR convention for a positive prediction).
    false_alarms = len(user) - np.searchsorted(sorted_user, thresholds, side="left")
    hits = len(impostor) - np.searchsorted(sorted_impostor, thresholds, side="left")
    miss = np.concatenate([[1.0], 1 - hits / len(impostor)])
    false_alarm = np.concatenate([[0.0], false_alarms / len(user)])

    gap = miss - false_alarm
    i = int(np.flatnonzero(gap >= 0)[-1])
    if i == len(gap) - 1:  # cannot happen: the last point has miss 0 and false alarm 1
        raise ValueError("ROC has no point with miss rate below false-alarm rate.")
    x = (miss[i], false_alarm[i])
    y = (miss[i + 1], false_alarm[i + 1])
    a = (x[0] - x[1]) / (y[1] - x[1] - y[0] + x[0])
    return float(x[0] + a * (y[0] - x[0]))
