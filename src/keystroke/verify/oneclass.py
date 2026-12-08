"""One-class verifiers on an embedding (decision 018, arms V1b, V2a, V2b, V2c).

V0 (mean Euclidean on unit vectors) and V1a (cosine to the centroid) live in
``keystroke.verify.embedding``. The arms here change one thing at a time:

- ``NearestNeighbour`` (V1b): minus the distance from the unit-length attempt to the nearest
  unit-length enrolment point.
- ``CentroidEuclidean`` (V2a): minus the plain Euclidean distance to the enrolment mean, with no
  unit-length step. In E1 space (WCCN) this is the Mahalanobis distance under the population's
  within-person covariance, which WCCN makes the identity.
- ``ShrunkScaled`` (V2b, V2c): as V2a, but each dimension is divided by the person's spread
  shrunk toward the population's: ``sigma_j^2 = (k s_j^2 + n0) / (k + n0)``, where ``s_j^2`` is
  the enrolment's biased variance (WCCN's convention, so the population value is 1). ``n0`` is
  how many attempts the population counts as; ``n0 = 0`` uses the person's spread alone.
"""

from dataclasses import dataclass

import numpy as np

N0 = 10.0  # decision 018: the population counts as ten attempts
VARIANCE_FLOOR = 1e-6  # guards a zero spread at n0 = 0


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@dataclass(frozen=True)
class NearestNeighbour:
    """V1b: higher means closer to the nearest enrolment point (unit vectors)."""

    enrolment: np.ndarray  # unit-length rows

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "NearestNeighbour":
        """Keep the unit-length enrolment points."""
        return cls(_unit(enrolment))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return minus the distance from each attempt to its nearest enrolment point."""
        diff = _unit(attempts)[:, None, :] - self.enrolment[None, :, :]
        return -np.linalg.norm(diff, axis=2).min(axis=1)


@dataclass(frozen=True)
class CentroidEuclidean:
    """V2a: higher means closer to the enrolment mean (no unit-length step)."""

    centre: np.ndarray

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "CentroidEuclidean":
        """Keep the mean of the enrolment points."""
        return cls(enrolment.mean(axis=0))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return minus the Euclidean distance from each attempt to the centre."""
        return -np.linalg.norm(attempts - self.centre, axis=1)


@dataclass(frozen=True)
class ShrunkScaled:
    """V2b / V2c: distance to the enrolment mean, per-dimension spread shrunk to 1."""

    centre: np.ndarray
    sigma: np.ndarray

    @classmethod
    def fit(cls, enrolment: np.ndarray, n0: float = N0) -> "ShrunkScaled":
        """Estimate the centre and the shrunk spread from ``k`` enrolment points.

        Raises:
            ValueError: ``n0`` is negative.

        """
        if n0 < 0:
            raise ValueError(f"n0 must be non-negative, got {n0}.")
        k = len(enrolment)
        centre = enrolment.mean(axis=0)
        variance = ((enrolment - centre) ** 2).mean(axis=0)
        shrunk = (k * variance + n0) / (k + n0)
        return cls(centre, np.sqrt(np.maximum(shrunk, VARIANCE_FLOOR)))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return minus the scaled distance from each attempt to the centre."""
        return -np.linalg.norm((attempts - self.centre) / self.sigma, axis=1)


def shrunk_fit(n0: float):
    """Return a ``fit`` for ``ShrunkScaled`` with a fixed ``n0`` (``score_group``'s signature)."""

    def fit(enrolment: np.ndarray) -> ShrunkScaled:
        return ShrunkScaled.fit(enrolment, n0=n0)

    return fit
