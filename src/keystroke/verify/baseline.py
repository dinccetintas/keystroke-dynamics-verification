"""Scaled Manhattan detector, the brief's required baseline (Part 3; wiki 04).

Template, from one subject's enrolment attempts only: the mean of each feature and its mean
absolute deviation around that mean (decision 001), floored at ``MAD_FLOOR`` (decision 003).
Score of an attempt ``x``: ``-sum_j |x_j - mean_j| / mad_j``. Killourhy & Maxion (2009, 5.5)
define the same sum as an anomaly score; the minus sign turns it into the brief's convention,
higher = more likely genuine.
"""

from dataclasses import dataclass

import numpy as np

# Decision 003: the reference clock's stated accuracy, in seconds. A guard only: on the
# 34 development subjects the smallest MAD is 0.0025 s, so it never triggers there.
MAD_FLOOR = 0.0002


@dataclass(frozen=True)
class ScaledManhattan:
    """One subject's template: feature means, floored MADs, and how many were floored."""

    mean: np.ndarray
    mad: np.ndarray
    n_floored: int

    @classmethod
    def fit(cls, enrolment: np.ndarray, floor: float = MAD_FLOOR) -> "ScaledManhattan":
        """Build a template from an ``(attempts, features)`` array of enrolment timings."""
        mean = enrolment.mean(axis=0)
        mad = np.abs(enrolment - mean).mean(axis=0)
        below = mad < floor
        return cls(mean=mean, mad=np.where(below, floor, mad), n_floored=int(below.sum()))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return one score per row of an ``(attempts, features)`` array.

        Raises:
            ValueError: the attempts have a different number of features than the template.

        """
        if attempts.shape[1] != self.mean.shape[0]:
            raise ValueError(
                f"Template has {self.mean.shape[0]} features, attempts have {attempts.shape[1]}."
            )
        terms = np.abs(attempts - self.mean) / self.mad
        observed = (~np.isnan(terms)).sum(axis=1)
        # Decision 017: a missing feature is skipped and the sum rescaled to all features, so it
        # counts neither for nor against the owner. Without NaN this is the brief's plain sum.
        return -np.nansum(terms, axis=1) * self.mean.shape[0] / observed
