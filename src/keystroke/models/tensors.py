"""The encoder's input arrays: clipped, standardised by type, with missing values made explicit.

Per window position (10) the encoder reads five numbers and one key index:

0. hold, clipped to [0, 0.5] s and standardised with the hold mean and standard deviation;
1. the flight into this key, clipped to [-0.5, 5] s and standardised with the flight statistics;
   the first position has no flight by construction: value 0, not marked missing;
2. 1 if the hold is missing, else 0;
3. 1 if the flight is missing, else 0;
4. 1 if the key was typed shifted, else 0.

Standardisation is by timing type, not by position (decision 008, item 4 amendment): a position
has a fixed key only on CMU. Statistics come only from the windows the scaler is fitted on, a
fold's training windows. A missing timing is 0 after standardisation, the population mean, with
its indicator set (decision 008, item 5). ``mask_timings`` drops timings at random during
training, with a drop probability drawn per window from U(0, 0.5).
"""

from dataclasses import dataclass

import numpy as np

from keystroke.data.cmu_keystrokes import CMU_KEYS
from keystroke.models.inputs import clip_timings, cmu_inputs
from keystroke.models.windows import KEY_INDEX, WINDOW, Windows

N_FEATURES = 5
HOLD, FLIGHT, HOLD_MISSING, FLIGHT_MISSING, SHIFT = range(N_FEATURES)
MASK_MAX = 0.5  # decision 008, item 5: q ~ U(0, 0.5) per training window

_CMU_KEYS = [(KEY_INDEX[key], shifted) for _, key, shifted in CMU_KEYS if key != "Enter"]


@dataclass(frozen=True)
class TimingScaler:
    """One mean and standard deviation for holds and one for flights, after clipping."""

    hold_mean: float
    hold_std: float
    flight_mean: float
    flight_std: float

    @classmethod
    def fit(cls, windows: Windows) -> "TimingScaler":
        """Fit on the clipped, non-missing timings of ``windows`` (a fold's training windows)."""
        hold, flight = clip_timings(windows.hold, windows.flight)
        return cls(
            hold_mean=float(np.nanmean(hold)),
            hold_std=float(np.nanstd(hold)),
            flight_mean=float(np.nanmean(flight)),
            flight_std=float(np.nanstd(flight)),
        )


@dataclass(frozen=True)
class EncoderArrays:
    """``features`` (n, 10, 5) float32 and ``key`` (n, 10) int64, as described above."""

    features: np.ndarray
    key: np.ndarray


def encoder_arrays(windows: Windows, scaler: TimingScaler) -> EncoderArrays:
    """Turn windows into the encoder's input arrays."""
    hold, flight = clip_timings(windows.hold, windows.flight)
    hold = (hold - scaler.hold_mean) / scaler.hold_std
    flight = (flight - scaler.flight_mean) / scaler.flight_std
    n = len(windows)
    features = np.zeros((n, WINDOW, N_FEATURES), dtype=np.float32)
    features[:, :, HOLD_MISSING] = np.isnan(hold)
    features[:, 1:, FLIGHT_MISSING] = np.isnan(flight)
    features[:, :, HOLD] = np.nan_to_num(hold, nan=0.0)
    features[:, 1:, FLIGHT] = np.nan_to_num(flight, nan=0.0)
    features[:, :, SHIFT] = windows.shifted
    return EncoderArrays(features=features, key=windows.key.astype(np.int64))


def mask_timings(features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a copy with timings dropped at random: value 0, indicator 1.

    Each window draws q ~ U(0, 0.5) and drops each of its 19 timings (10 holds, 9 flights)
    with probability q. The first position's structural flight is never touched.
    """
    out = features.copy()
    n = len(out)
    q = rng.uniform(0.0, MASK_MAX, size=(n, 1))
    drop_hold = rng.random((n, WINDOW)) < q
    drop_flight = rng.random((n, WINDOW)) < q
    drop_flight[:, 0] = False
    for value, missing, drop in (
        (HOLD, HOLD_MISSING, drop_hold),
        (FLIGHT, FLIGHT_MISSING, drop_flight),
    ):
        out[:, :, value][drop] = 0.0
        out[:, :, missing][drop] = 1.0
    return out


def windows_from_cmu_rows(rows: np.ndarray) -> Windows:
    """Windows from ``(n, 31)`` CMU timing rows, the form ``score_group`` hands to a verifier."""
    hold, flight = cmu_inputs(rows)
    n = len(rows)
    keys, shifted = zip(*_CMU_KEYS, strict=True)
    return Windows(
        subject=np.full(n, ""),
        unit=np.full(n, ""),
        key=np.tile(np.array(keys, dtype=np.int64), (n, 1)),
        shifted=np.tile(np.array(shifted, dtype=bool), (n, 1)),
        hold=hold.astype(float),
        flight=flight.astype(float),
    )
