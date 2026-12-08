"""Restrict any verifier to a subset of the 31 timing columns (feature ablations).

``score_group`` always hands a verifier all 31 CMU timing columns. Wrapping its ``fit`` with
``column_subset`` makes both the template and every scored attempt see only the kept
columns, so a dropped column cannot influence the score.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from keystroke.eval.scoring import Fit, Template


@dataclass(frozen=True)
class _SubsetTemplate:
    inner: Template
    keep: np.ndarray

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Score only the kept columns of an ``(attempts, features)`` array."""
        return self.inner.score(attempts[:, self.keep])


def column_subset(fit: Fit, keep: Sequence[int]) -> Fit:
    """Wrap ``fit`` so templates are fitted and applied on the columns in ``keep`` only.

    Raises (when the wrapped fit is called):
        ValueError: ``keep`` is empty, repeats a column, or names a column that does not exist.

    """
    index = np.asarray(keep, dtype=int)

    def fit_subset(enrolment: np.ndarray) -> Template:
        if index.size == 0 or len(set(index.tolist())) != index.size:
            raise ValueError("Keep a non-empty list of distinct columns.")
        if index.min() < 0 or index.max() >= enrolment.shape[1]:
            raise ValueError(f"Columns must lie in [0, {enrolment.shape[1]}).")
        return _SubsetTemplate(fit(enrolment[:, index]), index)

    return fit_subset
