"""Tests for the encoder's input: CMU columns, clipping, signed log, standardisation."""

import numpy as np
import pytest

from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.models.inputs import (
    FLIGHT_COLUMNS,
    HOLD_COLUMNS,
    Standardiser,
    clip_timings,
    cmu_inputs,
    signed_log,
)


def test_cmu_inputs_are_ten_holds_and_nine_flights_without_enter():
    assert len(HOLD_COLUMNS) == 10 and len(FLIGHT_COLUMNS) == 9
    assert not any("Return" in c for c in HOLD_COLUMNS + FLIGHT_COLUMNS)
    assert all(c.startswith("H.") for c in HOLD_COLUMNS)
    assert all(c.startswith("UD.") for c in FLIGHT_COLUMNS)


def test_cmu_inputs_take_the_named_columns_in_order():
    rows = np.arange(2 * 31, dtype=float).reshape(2, 31)
    hold, flight = cmu_inputs(rows)

    np.testing.assert_array_equal(hold[:, 0], rows[:, TIMING_COLUMNS.index("H.period")])
    np.testing.assert_array_equal(flight[:, -1], rows[:, TIMING_COLUMNS.index("UD.n.l")])


def test_clip_uses_the_parser_thresholds():
    hold, flight = clip_timings(np.array([0.1, 2.0]), np.array([-0.9, 25.9]))

    np.testing.assert_array_equal(hold, [0.1, 0.5])
    np.testing.assert_array_equal(flight, [-0.5, 5.0])


def test_signed_log_is_odd_monotone_and_zero_at_zero():
    x = np.linspace(-5, 5, 101)
    y = signed_log(x)

    assert signed_log(np.array([0.0]))[0] == 0.0
    np.testing.assert_allclose(signed_log(-x), -y)
    assert np.all(np.diff(y) > 0)


def test_signed_log_makes_equal_ratios_nearly_equal_steps():
    """Well above tau, a 20% slower key adds about the same amount for slow and fast typists."""
    fast = signed_log(np.array([0.12])) - signed_log(np.array([0.10]))
    slow = signed_log(np.array([0.48])) - signed_log(np.array([0.40]))

    assert fast[0] == pytest.approx(slow[0], rel=0.1)


def test_standardiser_uses_only_the_rows_it_was_fitted_on():
    train = np.array([[1.0, 10.0], [3.0, 30.0]])
    scaler = Standardiser.fit(train)

    np.testing.assert_allclose(scaler.apply(train), [[-1, -1], [1, 1]])
    np.testing.assert_allclose(scaler.apply(np.array([[2.0, 20.0]])), [[0, 0]])


def test_standardiser_refuses_constant_columns():
    with pytest.raises(ValueError):
        Standardiser.fit(np.array([[1.0, 2.0], [1.0, 3.0]]))
