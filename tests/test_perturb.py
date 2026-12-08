"""Test-time perturbations of CMU attempts for D8 (decision 017)."""

import numpy as np
import pytest

from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.eval.perturb import (
    ENCODER_INTERVALS,
    ENTER_INTERVALS,
    events,
    from_events,
    jitter_events,
    perturb,
    quantise_events,
)

COLS = list(TIMING_COLUMNS)


def _attempts(n: int = 50, seed: int = 0) -> np.ndarray:
    """Synthetic 31-column attempts obeying DD = previous H + UD."""
    rng = np.random.default_rng(seed)
    hold = rng.uniform(0.05, 0.15, size=(n, 11))
    ud = rng.uniform(-0.05, 0.3, size=(n, 10))
    x = np.empty((n, 31))
    for i in range(11):
        x[:, COLS.index(f"H.{_key(i)}")] = hold[:, i]
    for j in range(1, 11):
        pair = f"{_key(j - 1)}.{_key(j)}"
        x[:, COLS.index(f"UD.{pair}")] = ud[:, j - 1]
        x[:, COLS.index(f"DD.{pair}")] = hold[:, j - 1] + ud[:, j - 1]
    return x


def _key(i: int) -> str:
    return ["period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return"][i]


def test_events_round_trip_exactly():
    x = _attempts()
    press, release = events(x)
    assert press.shape == release.shape == (50, 11)
    np.testing.assert_allclose(from_events(press, release), x, atol=1e-12)


def test_zero_levels_return_the_attempts_unchanged():
    x = _attempts()
    for axis in ("missing", "noise", "quantise"):
        np.testing.assert_array_equal(perturb(x, axis, 0.0, seed=1), x)


def test_jitter_keeps_dd_equal_to_previous_hold_plus_ud():
    y = jitter_events(_attempts(), 0.02, np.random.default_rng(2))
    assert not np.allclose(y, _attempts())
    for j in range(1, 11):
        pair = f"{_key(j - 1)}.{_key(j)}"
        dd = y[:, COLS.index(f"DD.{pair}")]
        expected = y[:, COLS.index(f"H.{_key(j - 1)}")] + y[:, COLS.index(f"UD.{pair}")]
        np.testing.assert_allclose(dd, expected, atol=1e-12)


def test_jitter_hold_spread_is_sigma_times_root_two():
    x = _attempts(n=20_000)
    y = jitter_events(x, 0.01, np.random.default_rng(3))
    change = (y - x)[:, COLS.index("H.t")]
    assert abs(change.std() - 0.01 * np.sqrt(2)) < 0.0005


def test_every_column_is_masked_by_some_interval_and_holds_take_their_dd():
    assert len(ENCODER_INTERVALS) == 19
    assert len(ENTER_INTERVALS) == 2
    columns = {c for interval in (*ENCODER_INTERVALS, *ENTER_INTERVALS) for c in interval}
    assert columns == set(range(31))
    # a hold i < 10 also masks DD(i, i+1), which would otherwise give it back: DD = H + UD
    assert ENCODER_INTERVALS[0] == (COLS.index("H.period"), COLS.index("DD.period.t"))
    assert ENTER_INTERVALS[0] == (COLS.index("H.Return"),)


def test_no_dropped_hold_or_flight_can_be_recovered_from_what_is_left():
    y = perturb(_attempts(), "missing", 0.5, seed=8)
    for j in range(1, 11):
        pair = f"{_key(j - 1)}.{_key(j)}"
        h, ud, dd = (y[:, COLS.index(c)] for c in (f"H.{_key(j - 1)}", f"UD.{pair}", f"DD.{pair}"))
        # never exactly one of the three missing: two known values would give the third back
        assert not ((np.isnan(h) ^ np.isnan(ud)) & ~np.isnan(dd)).any()


@pytest.mark.parametrize("p", [0.1, 0.2, 0.3, 0.5])
def test_drop_removes_exactly_round_p_19_encoder_intervals(p):
    y = perturb(_attempts(), "missing", p, seed=4)
    hold_cols = [COLS.index(f"H.{_key(i)}") for i in range(10)]
    ud_cols = [COLS.index(f"UD.{_key(j - 1)}.{_key(j)}") for j in range(1, 10)]
    dropped = np.isnan(y[:, hold_cols]).sum(axis=1) + np.isnan(y[:, ud_cols]).sum(axis=1)
    assert (dropped == round(p * 19)).all()


def test_drop_sets_are_nested_across_levels():
    x = _attempts()
    masks = [np.isnan(perturb(x, "missing", p, seed=4)) for p in (0.1, 0.2, 0.3, 0.5)]
    for smaller, larger in zip(masks, masks[1:], strict=False):
        assert (larger | ~smaller).all()


def test_a_dropped_flight_masks_ud_and_dd_together():
    y = perturb(_attempts(), "missing", 0.5, seed=5)
    for j in range(1, 11):
        pair = f"{_key(j - 1)}.{_key(j)}"
        ud_missing = np.isnan(y[:, COLS.index(f"UD.{pair}")])
        assert np.isnan(y[ud_missing, COLS.index(f"DD.{pair}")]).all()


def test_enter_intervals_drop_with_probability_p():
    y = perturb(_attempts(n=20_000), "missing", 0.3, seed=6)
    share = np.isnan(y[:, COLS.index("H.Return")]).mean()
    assert abs(share - 0.3) < 0.02


def test_perturb_is_deterministic_and_seeds_differ():
    x = _attempts()
    a = perturb(x, "missing", 0.2, seed=7)
    np.testing.assert_array_equal(a, perturb(x, "missing", 0.2, seed=7))
    assert not np.array_equal(np.isnan(a), np.isnan(perturb(x, "missing", 0.2, seed=8)))


def test_noise_levels_share_one_draw():
    x = _attempts()
    small, large = perturb(x, "noise", 0.005, seed=9), perturb(x, "noise", 0.02, seed=9)
    np.testing.assert_allclose(large - x, 4 * (small - x), atol=1e-12)


def test_quantised_event_times_differ_by_whole_grid_steps():
    x = _attempts()
    y = quantise_events(x, 0.008, np.random.default_rng(10).uniform(0, 0.008, len(x)))
    steps = y[:, COLS.index("H.t")] / 0.008
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)
    assert np.abs(y - x).max() <= 0.008 + 1e-12


def test_perturb_refuses_an_unknown_axis():
    with pytest.raises(ValueError, match="axis"):
        perturb(_attempts(), "swap", 0.1, seed=0)
