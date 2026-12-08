"""Scorers on embeddings (decision 008, item 1).

``MeanEuclidean`` is the Phase 2 primary scorer: minus the mean Euclidean distance between
the L2-normalised attempt and each L2-normalised enrolment vector (as in TypeNet and the
KVC entries). ``CentroidCosine`` is one member of the diagnostic panel. ``transformed_fit``
puts any per-attempt transform (an encoder, or the raw-feature control row) in front of a
scorer, so ``score_group`` can keep passing the 31 CMU timing columns.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from keystroke.eval.scoring import Fit, Template

Transform = Callable[[np.ndarray], np.ndarray]


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@dataclass(frozen=True)
class MeanEuclidean:
    """Primary scorer: higher means closer to the enrolment vectors on average."""

    enrolment: np.ndarray  # L2-normalised

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "MeanEuclidean":
        """Keep the L2-normalised enrolment vectors."""
        return cls(_unit(enrolment))

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return minus the mean distance from each attempt to every enrolment vector."""
        diff = _unit(attempts)[:, None, :] - self.enrolment[None, :, :]
        return -np.linalg.norm(diff, axis=2).mean(axis=1)


@dataclass(frozen=True)
class CentroidCosine:
    """Panel scorer: cosine similarity to the mean of the normalised enrolment vectors."""

    centre: np.ndarray

    @classmethod
    def fit(cls, enrolment: np.ndarray) -> "CentroidCosine":
        """Average the L2-normalised enrolment vectors and normalise the average."""
        return cls(_unit(_unit(enrolment).mean(axis=0, keepdims=True))[0])

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return the cosine similarity of each attempt to the centre."""
        return _unit(attempts) @ self.centre


@dataclass(frozen=True)
class _TransformedTemplate:
    inner: Template
    transform: Transform

    def score(self, attempts: np.ndarray) -> np.ndarray:
        return self.inner.score(self.transform(attempts))


def transformed_fit(fit: Fit, transform: Transform) -> Fit:
    """Wrap ``fit`` so enrolment and scored attempts both pass through ``transform`` first."""

    def fit_transformed(enrolment: np.ndarray) -> Template:
        return _TransformedTemplate(fit(transform(enrolment)), transform)

    return fit_transformed
