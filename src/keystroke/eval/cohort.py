"""Which development attempts form the cohort and the two-class background (decision 018, item 3).

Only training subjects may enter (decision 001): in development CV the training half, in the
final system the 34 development subjects. Every builder raises ``ValueError`` when the training
list names a validation (or evaluation) subject, or when asked for a subject outside it. The two
sets are disjoint attempts of the same people:

| Set | Attempts per training subject | Used by |
| --- | --- | --- |
| Cohort attempts | sessions 5-8, reps 1-10 (40), mirroring the impostor test rows | Z-norm |
| Background | sessions 1-4, reps 1-10 (40) | two-class negatives |
| Cohort enrolment | the protocol's enrolment rows for the same k | T-norm cohort templates |
"""

from collections.abc import Collection

import pandas as pd

from keystroke.eval.protocol import IMPOSTOR_REPS, TEST_SESSIONS, enrolment_rows

BACKGROUND_SESSIONS = (1, 2, 3, 4)


def _training(table: pd.DataFrame, train: Collection[str], val: Collection[str]) -> pd.DataFrame:
    if set(train) & set(val):
        raise ValueError("A validation subject is among the training subjects.")
    rows = table[table["subject"].isin(train)]
    if set(rows["subject"]) & set(val):
        raise ValueError("A cohort or background attempt comes from a validation subject.")
    return rows


def cohort_rows(table: pd.DataFrame, train: Collection[str], val: Collection[str]) -> pd.DataFrame:
    """Return the training subjects' sessions 5-8, reps 1-10 (Z-norm's cohort attempts).

    Raises:
        ValueError: a validation subject would enter the cohort.

    """
    rows = _training(table, train, val)
    keep = rows["sessionIndex"].isin(TEST_SESSIONS) & rows["rep"].isin(IMPOSTOR_REPS)
    return rows[keep].reset_index(drop=True)


def background_rows(
    table: pd.DataFrame, train: Collection[str], val: Collection[str]
) -> pd.DataFrame:
    """Return the training subjects' sessions 1-4, reps 1-10 (two-class negatives).

    Raises:
        ValueError: a validation subject would enter the background.

    """
    rows = _training(table, train, val)
    keep = rows["sessionIndex"].isin(BACKGROUND_SESSIONS) & rows["rep"].isin(IMPOSTOR_REPS)
    return rows[keep].reset_index(drop=True)


def cohort_enrolment_rows(
    table: pd.DataFrame,
    subject: str,
    enroll_k: int,
    train: Collection[str],
    val: Collection[str],
) -> pd.DataFrame:
    """Return a training subject's enrolment rows for ``enroll_k`` (T-norm cohort templates).

    Raises:
        ValueError: ``subject`` is a validation subject or not a training subject.

    """
    if subject in set(val) or subject not in set(train):
        raise ValueError(f"{subject} is not a training subject; a validation subject is refused.")
    return enrolment_rows(_training(table, train, val), subject, enroll_k)
