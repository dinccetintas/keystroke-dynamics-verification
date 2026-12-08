"""E1, the carried model (decisions 008 item 9, 015, 017): WCCN on the 19 encoder inputs.

Per CMU attempt the inputs are the 10 holds and 9 flights (UD), clipped (decision 008, item 4),
then standardised per position with the training half's mean and standard deviation. A missing
input is filled (decision 017: the mean, i.e. 0 after standardisation; or the conditional mean
given the attempt's observed inputs), and WCCN maps the result into the embedding. Every number
comes from the training half; ``keystroke.eval.encoder_cv.fit_e1`` fits it on a fold.
"""

from dataclasses import dataclass

import numpy as np

from keystroke.models.impute import ConditionalMean, mean_fill
from keystroke.models.inputs import Standardiser, clip_timings, cmu_inputs
from keystroke.models.linear import LinearEmbedding, fit_wccn

FILLS = ("mean", "conditional")


def e1_inputs(rows: np.ndarray) -> np.ndarray:
    """Return the 19 clipped inputs (10 holds, then 9 flights) of ``(n, 31)`` CMU attempts."""
    hold, flight = clip_timings(*cmu_inputs(rows))
    return np.hstack([hold, flight])


@dataclass(frozen=True)
class E1:
    """A fitted E1: ``E1(rows)`` embeds ``(n, 31)`` CMU attempts into ``(n, 19)``."""

    position: Standardiser
    wccn: LinearEmbedding
    conditional: ConditionalMean
    fill: str = "mean"

    @classmethod
    def fit(cls, rows: np.ndarray, subjects: np.ndarray, fill: str = "mean") -> "E1":
        """Fit on clean training attempts ``rows`` with their subject labels.

        Raises:
            ValueError: ``fill`` is not one of ``FILLS``.

        """
        if fill not in FILLS:
            raise ValueError(f"Unknown fill {fill!r}; expected one of {FILLS}.")
        x = e1_inputs(rows)
        position = Standardiser.fit(x)
        z = position.apply(x)
        return cls(position, fit_wccn(z, subjects), ConditionalMean.fit(z), fill)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        """Embed attempts, filling missing inputs by the fitted rule."""
        z = self.position.apply(e1_inputs(rows))
        z = mean_fill(z) if self.fill == "mean" else self.conditional.apply(z)
        return self.wccn.apply(z)
