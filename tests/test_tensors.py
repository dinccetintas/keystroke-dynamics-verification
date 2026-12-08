"""Tests for the encoder's input arrays: clip, by-type scaling, missing values, masking."""

import numpy as np
import pytest

from keystroke.data.cmu import TIMING_COLUMNS, load_cmu
from keystroke.data.download import CMU_PATH
from keystroke.models.tensors import (
    N_FEATURES,
    TimingScaler,
    encoder_arrays,
    mask_timings,
    windows_from_cmu_rows,
)
from keystroke.models.windows import KEY_VOCAB, WINDOW, Windows, cmu_windows


def windows(hold, flight):
    """Windows with the given timings; keys and shift are fixed."""
    hold, flight = np.atleast_2d(hold).astype(float), np.atleast_2d(flight).astype(float)
    n = len(hold)
    return Windows(
        subject=np.array(["s"] * n),
        unit=np.array([str(i) for i in range(n)]),
        key=np.zeros((n, WINDOW), dtype=np.int64),
        shifted=np.zeros((n, WINDOW), dtype=bool),
        hold=hold,
        flight=flight,
    )


TRAIN = windows(
    np.tile([0.1, 0.2] * 5, (4, 1)),  # holds: mean 0.15, sd 0.05
    np.tile([0.0, 0.2, 0.0, 0.2, 0.0, 0.2, 0.0, 0.2, 0.1], (4, 1)),
)


def test_scaler_uses_one_mean_and_sd_per_timing_type():
    scaler = TimingScaler.fit(TRAIN)

    assert scaler.hold_mean == pytest.approx(0.15)
    assert scaler.hold_std == pytest.approx(0.05)
    assert scaler.flight_mean == pytest.approx(np.mean([0, 0.2] * 4 + [0.1]))


def test_scaler_clips_first_and_ignores_missing_values():
    w = windows([[0.1, 0.2] * 5, [9.0] + [np.nan] * 9], [[0.0] * 9, [0.0] * 9])

    scaler = TimingScaler.fit(w)

    holds = [0.1, 0.2] * 5 + [0.5]  # 9 s is clipped to 0.5 s; NaN are skipped
    assert scaler.hold_mean == pytest.approx(np.mean(holds))


def test_arrays_have_two_timings_two_indicators_and_shift_per_position():
    arrays = encoder_arrays(TRAIN, TimingScaler.fit(TRAIN))

    assert N_FEATURES == 5
    assert arrays.features.shape == (4, WINDOW, N_FEATURES)
    assert arrays.key.shape == (4, WINDOW)
    np.testing.assert_allclose(arrays.features[0, :, 0], [-1, 1] * 5)  # standardised holds


def test_first_position_has_no_flight_and_is_not_marked_missing():
    """The flight into a window's first key is absent by construction, the same in every window."""
    arrays = encoder_arrays(TRAIN, TimingScaler.fit(TRAIN))

    assert (arrays.features[:, 0, 1] == 0).all()
    assert (arrays.features[:, 0, 3] == 0).all()


def test_missing_timing_becomes_zero_with_its_indicator_set():
    w = windows([[0.1, np.nan] + [0.15] * 8], [[0.1] * 4 + [np.nan] + [0.1] * 4])

    f = encoder_arrays(w, TimingScaler.fit(TRAIN)).features[0]

    assert f[1, 0] == 0 and f[1, 2] == 1  # hold at position 1
    assert f[5, 1] == 0 and f[5, 3] == 1  # flight 4 enters position 5
    assert f[:, 2].sum() == 1 and f[:, 3].sum() == 1
    assert not np.isnan(f).any()


def test_masking_drops_only_real_timings_and_marks_them():
    arrays = encoder_arrays(
        windows(np.full((2000, 10), 0.2), np.full((2000, 9), 0.1)), (TimingScaler.fit(TRAIN))
    )

    masked = mask_timings(arrays.features, np.random.default_rng(0))

    dropped_hold = masked[:, :, 2] == 1
    assert (masked[:, :, 0][dropped_hold] == 0).all()
    assert (masked[:, 0, 3] == 0).all()  # the structural first flight is never "dropped"
    share = (masked[:, :, 2:4].sum(axis=(1, 2))) / 19
    assert share.mean() == pytest.approx(0.25, abs=0.01)  # q ~ U(0, 0.5)
    assert share.max() < 1  # q never exceeds 0.5, so no window loses everything in practice
    assert (masked[:, :, 4] == arrays.features[:, :, 4]).all()  # shift bit untouched
    assert (arrays.features[:, :, 2:4] == 0).all()  # input not modified in place


def test_masking_is_seeded():
    arrays = encoder_arrays(TRAIN, TimingScaler.fit(TRAIN))

    a = mask_timings(arrays.features, np.random.default_rng(3))
    b = mask_timings(arrays.features, np.random.default_rng(3))

    np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_cmu_rows_give_the_same_windows_as_the_keystroke_path():
    """``score_group`` hands the verifier 31-column rows; they must become the same windows."""
    table = load_cmu().head(50)

    from_rows = windows_from_cmu_rows(table[TIMING_COLUMNS].to_numpy())
    reference = cmu_windows(table)

    np.testing.assert_allclose(from_rows.hold, reference.hold, atol=1e-12)
    np.testing.assert_allclose(from_rows.flight, reference.flight, atol=1e-12)
    np.testing.assert_array_equal(from_rows.key, reference.key)
    np.testing.assert_array_equal(from_rows.shifted, reference.shifted)
    assert [KEY_VOCAB[i] for i in from_rows.key[0]] == list(".tie5roanl")
