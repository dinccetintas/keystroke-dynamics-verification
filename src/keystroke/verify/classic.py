"""The three detectors of the CMU benchmark's R script, for the Killourhy & Maxion check only.

Ported from https://www.cs.cmu.edu/~keystroke/evaluation-script.R. The R functions return
anomaly scores (higher = more unusual); these return their negation, so that like every
verifier here a higher score means more likely genuine. Euclidean and Mahalanobis are
squared distances, as in R.
"""

from dataclasses import dataclass

import numpy as np

# MASS::ginv drops singular values below sqrt(machine epsilon) times the largest one.
GINV_RTOL = float(np.sqrt(np.finfo(float).eps))


@dataclass(frozen=True)
class Euclidean:
    """Negative squared Euclidean distance to the enrolment mean."""

    mean: np.ndarray

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "Euclidean":
        """Keep the mean of each feature."""
        return cls(mean=enrolment.mean(axis=0))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """One score per row; 0 at the mean."""
        return -((attempts - self.mean) ** 2).sum(axis=1)


@dataclass(frozen=True)
class Manhattan:
    """Negative Manhattan (sum of absolute differences) distance to the enrolment mean."""

    mean: np.ndarray

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "Manhattan":
        """Keep the mean of each feature."""
        return cls(mean=enrolment.mean(axis=0))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """One score per row; 0 at the mean."""
        return -np.abs(attempts - self.mean).sum(axis=1)


@dataclass(frozen=True)
class Mahalanobis:
    """Negative squared Mahalanobis distance, with the covariance's pseudo-inverse.

    CMU's timings satisfy UD = DD - H exactly, so the 31x31 covariance is singular; like
    the R script (``ginv``) we use the Moore-Penrose pseudo-inverse with ginv's tolerance.
    """

    mean: np.ndarray
    cov_inv: np.ndarray

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "Mahalanobis":
        """Keep the mean and the pseudo-inverse of the sample covariance (n - 1, as R's cov)."""
        cov = np.cov(enrolment, rowvar=False)
        return cls(mean=enrolment.mean(axis=0), cov_inv=np.linalg.pinv(cov, rtol=GINV_RTOL))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """One score per row; 0 at the mean."""
        diff = attempts - self.mean
        return -np.einsum("ij,jk,ik->i", diff, self.cov_inv, diff)
