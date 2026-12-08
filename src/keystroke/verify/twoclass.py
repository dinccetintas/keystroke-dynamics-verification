"""Two-class verifier on an embedding (decision 018, arm V3).

A subject's enrolment points are the positives and a fixed background of development subjects'
attempts the negatives (brief, Part 3: never other evaluation subjects). Logistic regression with
an L2 penalty (``l1_ratio = 0``), C = 1 and balanced class weights (each class weighs as much in
total, however few the positives), solver lbfgs (deterministic: tested; an unconverged fit raises).
The score is the decision function, the
log-odds ``x @ coef + intercept``; it is computed from the stored coefficients so a template can be
saved and reloaded as plain numbers.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

C = 1.0  # decision 018, fixed, not tuned
MAX_ITER = 10_000


@dataclass(frozen=True)
class LogisticVerifier:
    """V3: higher means more on the enrolment side of the learned boundary."""

    coef: np.ndarray  # (d,)
    intercept: float

    @classmethod
    def fit(cls, enrolment: np.ndarray, background: np.ndarray) -> "LogisticVerifier":
        """Fit enrolment (label 1) against ``background`` (label 0)."""
        x = np.vstack([enrolment, background])
        y = np.r_[np.ones(len(enrolment)), np.zeros(len(background))]
        model = LogisticRegression(
            C=C, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=MAX_ITER
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)  # an unconverged fit is refused
            model.fit(x, y)
        return cls(model.coef_[0].copy(), float(model.intercept_[0]))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return the log-odds of each attempt being the enrolled person."""
        return attempts @ self.coef + self.intercept


def two_class_fit(background: np.ndarray):
    """Return a ``fit`` that trains against a fixed ``background`` (``score_group``'s signature)."""

    def fit(enrolment: np.ndarray) -> LogisticVerifier:
        return LogisticVerifier.fit(enrolment, background)

    return fit
