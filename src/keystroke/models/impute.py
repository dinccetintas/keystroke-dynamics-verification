"""E1's two rules for a missing timing (decision 017; wiki 14).

Both act on the standardised 19 inputs, before WCCN:

- ``mean_fill``: a missing value becomes 0, the training mean.
- ``ConditionalMean``: a missing value becomes its Gaussian conditional mean given the
  attempt's observed values, ``mu_m + S_mo S_oo^-1 (x_o - mu_o)``, from the training half's mean
  and (biased) covariance. A row with nothing observed gets the mean; observed values are never
  changed. Fitted on training rows only; nothing to tune.
"""

from dataclasses import dataclass

import numpy as np


def mean_fill(z: np.ndarray) -> np.ndarray:
    """Replace NaN with 0 (the training mean of standardised inputs)."""
    return np.nan_to_num(z, nan=0.0)


@dataclass(frozen=True)
class ConditionalMean:
    """Gaussian conditional-mean imputation from a training mean and covariance."""

    mean: np.ndarray  # (d,)
    cov: np.ndarray  # (d, d)

    @classmethod
    def fit(cls, train: np.ndarray) -> "ConditionalMean":
        """Fit on complete ``(n, d)`` training rows."""
        return cls(mean=train.mean(axis=0), cov=np.cov(train, rowvar=False, bias=True))

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Fill the NaN entries of ``(n, d)`` rows; rows are grouped by their missing pattern."""
        out = x.copy()
        missing = np.isnan(x)
        patterns, inverse = np.unique(missing, axis=0, return_inverse=True)
        for index, pattern in enumerate(patterns):
            if not pattern.any():
                continue
            rows = np.flatnonzero(inverse.ravel() == index)
            m, o = np.flatnonzero(pattern), np.flatnonzero(~pattern)
            if len(o) == 0:
                out[np.ix_(rows, m)] = self.mean[m]
                continue
            weights = np.linalg.solve(self.cov[np.ix_(o, o)], self.cov[np.ix_(o, m)])
            out[np.ix_(rows, m)] = self.mean[m] + (x[np.ix_(rows, o)] - self.mean[o]) @ weights
        return out
