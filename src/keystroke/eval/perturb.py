"""Test-time perturbations of CMU attempts for the D8 robustness test (decision 017).

An attempt's 31 timings are 22 events: the press and release of 11 keys (DD = previous H + UD
holds exactly in CMU; wiki 14). Three perturbations, never combined:

- **missing**: a time interval becomes NaN. Exactly ``round(p * 19)`` of the 19 non-Enter
  intervals (the encoders' inputs) are dropped per attempt; Enter's two intervals, seen only by
  the baseline, are each dropped with probability ``p``. A dropped flight masks its UD and DD; a
  dropped hold also masks the DD that contains it, since DD = H + UD would give it back. No model
  can recover a dropped interval from what is left.
- **noise**: every event time gets independent N(0, sigma²) noise; the 31 timings are
  recomputed from the noisy events.
- **quantise**: every event time is rounded to a clock grid of ``g`` seconds whose phase is
  drawn per attempt, as a coarse browser clock would record it.

``perturb`` uses common random numbers: one draw per attempt for each axis and seed, shared by
every level (drop sets are nested as p grows; noise is the same draw times sigma), and level 0
returns the attempts unchanged. The draw follows the row order of the array, so callers perturb
one fixed table once and every arm reads that copy.
"""

import numpy as np

from keystroke.data.cmu import TIMING_COLUMNS

KEYS = ("period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return")
_COLS = list(TIMING_COLUMNS)
_HOLD = [_COLS.index(f"H.{k}") for k in KEYS]
_DD = [_COLS.index(f"DD.{a}.{b}") for a, b in zip(KEYS, KEYS[1:], strict=False)]
_UD = [_COLS.index(f"UD.{a}.{b}") for a, b in zip(KEYS, KEYS[1:], strict=False)]

# Columns masked by each interval: holds of keys 0-9 (with the DD that contains them), then
# flights into keys 1-9 (UD and DD); Enter's hold and the flight into Enter.
ENCODER_INTERVALS = tuple((_HOLD[i], _DD[i]) for i in range(10)) + tuple(
    (_UD[j], _DD[j]) for j in range(9)
)
ENTER_INTERVALS = ((_HOLD[10],), (_UD[9], _DD[9]))
AXES = {"missing": 0, "noise": 1, "quantise": 2}


def events(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return press and release times ``(n, 11)`` of ``(n, 31)`` attempts; first press at 0."""
    press = np.zeros((len(x), len(KEYS)))
    press[:, 1:] = np.cumsum(x[:, _DD], axis=1)
    return press, press + x[:, _HOLD]


def from_events(press: np.ndarray, release: np.ndarray) -> np.ndarray:
    """Return the 31 timings of attempts given as press and release times."""
    x = np.empty((len(press), len(_COLS)))
    x[:, _HOLD] = release - press
    x[:, _DD] = press[:, 1:] - press[:, :-1]
    x[:, _UD] = press[:, 1:] - release[:, :-1]
    return x


def jitter_events(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add N(0, sigma²) to every event time and recompute the 31 timings."""
    press, release = events(x)
    return from_events(
        press + rng.normal(0.0, sigma, press.shape),
        release + rng.normal(0.0, sigma, release.shape),
    )


def drop_intervals(
    x: np.ndarray, p: float, order: np.ndarray, enter_draw: np.ndarray
) -> np.ndarray:
    """Mask each row's first ``round(p * 19)`` intervals in ``order``; Enter's where draw < p."""
    y = x.copy()
    n_drop = round(p * len(ENCODER_INTERVALS))
    for i, cols in enumerate(ENCODER_INTERVALS):
        rows = (order[:, :n_drop] == i).any(axis=1)
        y[np.ix_(rows, list(cols))] = np.nan
    for i, cols in enumerate(ENTER_INTERVALS):
        y[np.ix_(enter_draw[:, i] < p, list(cols))] = np.nan
    return y


def quantise_events(x: np.ndarray, grid: float, phase: np.ndarray) -> np.ndarray:
    """Round every event time to ``phase + grid * integer`` (one phase per attempt)."""
    press, release = events(x)
    offset = phase[:, None]
    return from_events(
        offset + grid * np.round((press - offset) / grid),
        offset + grid * np.round((release - offset) / grid),
    )


def perturb(x: np.ndarray, axis: str, level: float, seed: int) -> np.ndarray:
    """Perturb ``(n, 31)`` attempts on one axis at one level (fraction or seconds).

    Raises:
        ValueError: ``axis`` is not one of ``AXES``.

    """
    if axis not in AXES:
        raise ValueError(f"Unknown axis {axis!r}; expected one of {sorted(AXES)}.")
    if level == 0:
        return x.copy()
    rng = np.random.default_rng([seed, AXES[axis]])
    if axis == "missing":
        order = np.argsort(rng.random((len(x), len(ENCODER_INTERVALS))), axis=1)
        return drop_intervals(x, level, order, rng.random((len(x), len(ENTER_INTERVALS))))
    if axis == "noise":
        return jitter_events(x, level, rng)
    return quantise_events(x, level, rng.random(len(x)) * level)
