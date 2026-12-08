"""Score a group of subjects under the brief's protocol into the ``scores.csv`` layout.

For each subject of the group and each enrolment size, a template is fitted on that
subject's enrolment rows only, then scores the subject's test rows (200 genuine, 640
impostor). The same function scores a validation half in development cross-validation
and, after the freeze, the evaluation subjects.

Any verifier plugs in through ``fit``: a function from an ``(attempts, features)`` array to
a template object with a ``score`` method (higher = more likely genuine).
"""

from collections.abc import Callable, Collection
from typing import Protocol

import numpy as np
import pandas as pd

from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.eval.protocol import ENROLL_KS, enrolment_rows, test_rows

SCORE_COLUMNS = ["subject", "enroll_k", "attempt_subject", "sessionIndex", "rep", "label", "score"]


class Template(Protocol):
    """What a fitted verifier must offer: one score per attempt."""

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return one score per row, higher = more likely the template's owner."""
        ...


Fit = Callable[[np.ndarray], Template]


def score_group(
    table: pd.DataFrame,
    group: Collection[str],
    fit: Fit,
    enroll_ks: tuple[int, ...] = ENROLL_KS,
    test_table: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, int], Template]]:
    """Return the scores of every subject in ``group`` and the templates that produced them.

    ``table`` may hold more subjects than ``group`` (a training half, for instance); only
    group members build templates or act as impostors. The templates are returned keyed by
    ``(subject, enroll_k)`` so callers can report diagnostics such as floored deviations.

    ``test_table`` (decision 017) holds the same attempts as ``table`` with perturbed timings:
    templates are fitted on ``table``'s clean enrolment rows and score ``test_table``'s test
    rows. By default both are ``table``.

    Raises:
        ValueError: ``test_table`` does not hold the same attempts, in the same order.

    """
    ids = ["subject", "sessionIndex", "rep"]
    if test_table is None:
        test_table = table
    elif not table[ids].reset_index(drop=True).equals(test_table[ids].reset_index(drop=True)):
        raise ValueError("test_table must hold the same attempts as table, in the same order.")
    parts = []
    templates = {}
    for enroll_k in enroll_ks:
        for subject in sorted(group):
            template = fit(enrolment_rows(table, subject, enroll_k)[TIMING_COLUMNS].to_numpy())
            rows = test_rows(test_table, subject, group)
            parts.append(
                rows.assign(
                    subject=subject,
                    enroll_k=enroll_k,
                    score=template.score(rows[TIMING_COLUMNS].to_numpy()),
                )[SCORE_COLUMNS]
            )
            templates[(subject, enroll_k)] = template
    return pd.concat(parts, ignore_index=True), templates
