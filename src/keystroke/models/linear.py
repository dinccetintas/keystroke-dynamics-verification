"""Linear embeddings learned from training subjects: WCCN and LDA (decision 008, item 9).

Both are fitted on a fold's training half and applied unchanged to unseen subjects.

- **WCCN** (Hatch et al. 2006; Dehak et al. 2011, Eq. 13-14): W is the mean over subjects of
  each subject's covariance around its own mean; the embedding is ``(x - m) @ B`` with
  ``B @ B.T = W^-1`` (Cholesky), so the within-subject covariance becomes the identity.
- **LDA**: WCCN, then the eigenvectors of the whitened between-subject covariance with the
  largest eigenvalues (the directions in which subject means spread most relative to the
  within-subject noise). This solves Fisher's generalised eigenproblem and keeps the output
  whitened within subject; at most ``n_subjects - 1`` directions carry between-subject spread.

``m`` is the training mean, so the origin used by L2 normalisation is the training centre.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearEmbedding:
    """``apply(x) = (x - mean) @ matrix``."""

    mean: np.ndarray  # (d,)
    matrix: np.ndarray  # (d, d_out)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Embed ``(n, d)`` rows into ``(n, d_out)``."""
        return (x - self.mean) @ self.matrix


def within_class_covariance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean over classes of each class's biased covariance around its own mean."""
    classes = np.unique(y)
    total = np.zeros((x.shape[1], x.shape[1]))
    for c in classes:
        centred = x[y == c] - x[y == c].mean(axis=0)
        total += centred.T @ centred / len(centred)
    return total / len(classes)


def between_class_covariance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Covariance of the class means around their mean, each class weighted equally."""
    means = np.stack([x[y == c].mean(axis=0) for c in np.unique(y)])
    centred = means - means.mean(axis=0)
    return centred.T @ centred / len(means)


def fit_wccn(x: np.ndarray, y: np.ndarray) -> LinearEmbedding:
    """Fit WCCN on rows ``x`` with subject labels ``y``."""
    b = np.linalg.cholesky(np.linalg.inv(within_class_covariance(x, y)))
    return LinearEmbedding(mean=x.mean(axis=0), matrix=b)


def fit_lda(x: np.ndarray, y: np.ndarray, n_components: int | None = None) -> LinearEmbedding:
    """Fit LDA keeping ``n_components`` directions (default: all ``n_subjects - 1``).

    Raises:
        ValueError: more directions are asked for than the classes and inputs allow.

    """
    limit = min(len(np.unique(y)) - 1, x.shape[1])
    n_components = limit if n_components is None else n_components
    if not 1 <= n_components <= limit:
        raise ValueError(f"LDA can keep 1 to {limit} directions, not {n_components}.")
    wccn = fit_wccn(x, y)
    spread = between_class_covariance(wccn.apply(x), y)
    values, vectors = np.linalg.eigh(spread)  # ascending
    keep = vectors[:, np.argsort(values)[::-1][:n_components]]
    return LinearEmbedding(mean=wccn.mean, matrix=wccn.matrix @ keep)
