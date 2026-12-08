"""The encoder's input: which timings it reads and how they are scaled (decision 008).

A CMU attempt without Enter is 10 keystrokes: 10 holds and 9 flights (UD). Timings are
clipped at the parser's thresholds (decision 006: hold 0.5 s, flight 5 s), so CMU outliers,
which the parser never touches, are bounded like external data. An optional signed log then
makes relative differences equal across fast and slow typists. Standardisation statistics
come only from the rows the standardiser is fitted on: a fold's training half.
"""

from dataclasses import dataclass

import numpy as np

from keystroke.data.cmu import KEYS, TIMING_COLUMNS

CONTENT_KEYS = [key for key in KEYS if key != "Return"]
HOLD_COLUMNS = [f"H.{key}" for key in CONTENT_KEYS]
FLIGHT_COLUMNS = [f"UD.{a}.{b}" for a, b in zip(CONTENT_KEYS, CONTENT_KEYS[1:], strict=False)]
HOLD_MAX = 0.5  # decision 006: holds above this are masked in external data
FLIGHT_MAX = 5.0  # decision 006: external segments are split above this
FLIGHT_MIN = -0.5  # an overlap cannot exceed the previous key's hold
TAU = 0.01  # seconds; fixed in advance, about the browser clock's precision (not tuned)

_HOLD_INDEX = [TIMING_COLUMNS.index(c) for c in HOLD_COLUMNS]
_FLIGHT_INDEX = [TIMING_COLUMNS.index(c) for c in FLIGHT_COLUMNS]


def cmu_inputs(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``(attempts, 31)`` CMU timing rows into holds ``(n, 10)`` and flights ``(n, 9)``."""
    return rows[:, _HOLD_INDEX], rows[:, _FLIGHT_INDEX]


def clip_timings(hold: np.ndarray, flight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bound holds to [0, 0.5] s and flights to [-0.5, 5] s."""
    return np.clip(hold, 0.0, HOLD_MAX), np.clip(flight, FLIGHT_MIN, FLIGHT_MAX)


def signed_log(x: np.ndarray, tau: float = TAU) -> np.ndarray:
    """``sign(x) * log(1 + |x| / tau)``: keeps the sign of an overlap, compresses long tails."""
    return np.sign(x) * np.log1p(np.abs(x) / tau)


@dataclass(frozen=True)
class Standardiser:
    """Per-column mean and standard deviation from the rows it was fitted on."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, rows: np.ndarray) -> "Standardiser":
        """Fit on ``(n, d)`` rows, normally every attempt of a fold's training half.

        Raises:
            ValueError: a column is constant, so it cannot be scaled.

        """
        std = rows.std(axis=0)
        if np.any(std == 0):
            raise ValueError("Cannot standardise a constant column.")
        return cls(mean=rows.mean(axis=0), std=std)

    def apply(self, rows: np.ndarray) -> np.ndarray:
        """Return ``(rows - mean) / std``."""
        return (rows - self.mean) / self.std
