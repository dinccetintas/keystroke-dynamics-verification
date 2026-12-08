"""Tests for 10-keystroke windows, the key vocabulary and the clock-grid filter (decision 008)."""

import numpy as np
import pandas as pd
import pytest

from keystroke.data.cmu import TIMING_COLUMNS, load_cmu
from keystroke.data.download import CMU_PATH
from keystroke.data.keystrokes import KEYSTROKE_COLUMNS
from keystroke.models.inputs import cmu_inputs
from keystroke.models.windows import (
    KEY_VOCAB,
    WINDOW,
    cmu_windows,
    concat_windows,
    external_windows,
    keep_users,
    make_windows,
    on_clock_grid,
    shuffle_persons,
)
from keystroke.paths import REPO_ROOT

PROCESSED = REPO_ROOT / "data" / "processed"


def segment(subject, unit, n, seg=0, hold=0.1, keys=None, start=0.0):
    """``n`` keystrokes of one segment; holds and flights encode the position for checking."""
    keys = keys or ["a"] * n
    return pd.DataFrame(
        {
            "source": "test",
            "subject": subject,
            "session": 1,
            "unit": unit,
            "segment": seg,
            "idx": range(n),
            "key": keys,
            "shifted": False,
            "hold": [hold + i / 1000 for i in range(n)],
            "flight": [np.nan] + [start + i / 100 for i in range(1, n)],
            "t_press": np.arange(n, dtype=float),
        }
    )[KEYSTROKE_COLUMNS]


def test_vocabulary_is_fixed_and_holds_every_cmu_key():
    assert len(KEY_VOCAB) == 50
    assert len(set(KEY_VOCAB)) == 50
    assert {".", "t", "i", "e", "5", "r", "o", "a", "n", "l", "Enter", "Space", "UNK"} <= set(
        KEY_VOCAB
    )


def test_segment_gives_non_overlapping_windows_from_its_start():
    windows = make_windows(segment("u1", "s1", 25))

    assert len(windows) == 2  # keystrokes 0-9 and 10-19; 20-24 are too few
    np.testing.assert_allclose(windows.hold[0], [0.1 + i / 1000 for i in range(10)])
    np.testing.assert_allclose(windows.hold[1], [0.1 + i / 1000 for i in range(10, 20)])


def test_first_flight_of_each_window_is_dropped():
    """A window reads 10 holds and the 9 flights between its own keys, as a CMU attempt does."""
    windows = make_windows(segment("u1", "s1", 20))

    assert windows.flight.shape == (2, WINDOW - 1)
    np.testing.assert_allclose(windows.flight[0], [i / 100 for i in range(1, 10)])
    np.testing.assert_allclose(windows.flight[1], [i / 100 for i in range(11, 20)])


def test_windows_never_cross_a_segment_or_unit():
    frame = pd.concat(
        [
            segment("u1", "s1", 6, seg=0),
            segment("u1", "s1", 6, seg=1),  # 12 keys in the unit, but no 10 in one segment
            segment("u1", "s2", 9),
            segment("u2", "s1", 10),
        ],
        ignore_index=True,
    )

    windows = make_windows(frame)

    assert len(windows) == 1
    assert windows.subject.tolist() == ["u2"]


def test_missing_timings_stay_missing():
    frame = segment("u1", "s1", 10)
    frame.loc[3, "hold"] = np.nan

    windows = make_windows(frame)

    assert np.isnan(windows.hold[0, 3])
    assert np.isnan(windows.hold).sum() == 1


def test_keys_become_vocabulary_ids_and_shift_is_a_separate_bit():
    keys = ["r", "e", "a", "d", "Space", "t", "h", "i", "s", "."]
    frame = segment("u1", "s1", 10, keys=keys)
    frame.loc[0, "shifted"] = True

    windows = make_windows(frame)

    assert [KEY_VOCAB[i] for i in windows.key[0]] == keys
    assert windows.shifted[0].tolist() == [True] + [False] * 9


def test_unknown_key_name_is_refused():
    with pytest.raises(ValueError):
        make_windows(segment("u1", "s1", 10, keys=["Shift"] * 10))


def test_windows_keep_the_order_segments_appear_in():
    frame = pd.concat([segment("b", "x", 10), segment("a", "y", 10)], ignore_index=True)

    assert make_windows(frame).subject.tolist() == ["b", "a"]


def test_take_selects_rows_of_every_field():
    windows = make_windows(pd.concat([segment("a", "x", 10), segment("b", "y", 10)]))

    picked = windows.take(np.array([1]))

    assert picked.subject.tolist() == ["b"]
    assert picked.unit.tolist() == ["y"]
    assert picked.hold.shape == (1, WINDOW)


def test_concat_lays_windows_end_to_end_in_every_field():
    a = make_windows(segment("a", "x", 20))
    b = make_windows(segment("b", "y", 10, hold=0.2))

    both = concat_windows([a, b])

    assert both.subject.tolist() == ["a", "a", "b"]
    assert both.unit.tolist() == ["x", "x", "y"]
    np.testing.assert_array_equal(both.hold[2], b.hold[0])
    np.testing.assert_array_equal(both.flight[:2], a.flight)
    assert both.key.shape == (3, WINDOW)


def test_keep_users_keeps_only_their_windows_in_order():
    windows = make_windows(
        pd.concat([segment("a", "x", 20), segment("b", "y", 10), segment("c", "z", 10)])
    )

    kept = keep_users(windows, ["c", "a"])

    assert kept.subject.tolist() == ["a", "a", "c"]
    assert kept.unit.tolist() == ["x", "x", "z"]
    with pytest.raises(ValueError, match="d"):
        keep_users(windows, ["a", "d"])


def test_clock_grid_rule_flags_users_with_most_holds_on_8_ms():
    on_grid = segment("grid", "s1", 20, hold=0.0)
    on_grid["hold"] = [0.008 * (10 + i % 5) for i in range(20)]
    one_ms = segment("fine", "s1", 20)  # 0.100, 0.101, ...: about 1 in 8 on the grid

    flagged = on_clock_grid(pd.concat([on_grid, one_ms], ignore_index=True))

    assert flagged == {"grid"}


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_a_cmu_attempt_is_exactly_one_window_matching_the_encoder_input():
    table = load_cmu().head(500)

    windows = cmu_windows(table)
    hold, flight = cmu_inputs(table[TIMING_COLUMNS].to_numpy())

    assert len(windows) == len(table)
    assert windows.subject.tolist() == table["subject"].tolist()
    np.testing.assert_allclose(windows.hold, hold, atol=1e-12)
    np.testing.assert_allclose(windows.flight, flight, atol=1e-12)
    assert [KEY_VOCAB[i] for i in windows.key[0]] == list(".tie5roanl")
    assert windows.shifted[0].tolist() == [False] * 5 + [True] + [False] * 4
    assert len(set(zip(windows.subject, windows.unit, strict=True))) == len(table)  # one unit each


@pytest.mark.skipif(
    not (PROCESSED / "aalto.parquet").exists(),
    reason="external data not parsed (make parse-external)",
)
def test_training_windows_match_the_counts_in_decision_008():
    """Known answers from decision 008, items 3 and 6 (train users, after the grid filter)."""
    aalto, aalto_log = external_windows("aalto")
    ca159, ca159_log = external_windows("ca159")

    assert aalto_log == {"users": 15_462, "removed_on_clock_grid": 538, "windows": 742_776}
    assert ca159_log == {"users": 124, "removed_on_clock_grid": 0, "windows": 22_798}
    assert np.median(pd.Series(aalto.subject).value_counts()) == 48
    assert np.median(pd.Series(ca159.subject).value_counts()) == pytest.approx(186, abs=0.5)


def test_shuffled_persons_keep_units_whole_and_each_persons_unit_count():
    parts = [
        segment(f"p{i}", str(u), 10, hold=0.1 + i / 100) for i in range(6) for u in range(i + 2)
    ]
    windows = make_windows(pd.concat(parts))

    shuffled = shuffle_persons(windows, seed=0)

    np.testing.assert_array_equal(shuffled.hold, windows.hold)  # timings untouched, same order
    assert len(set(shuffled.unit)) == len(windows)  # "1" of p0 and "1" of p1 stay apart
    for unit in set(shuffled.unit):
        assert len(set(shuffled.subject[shuffled.unit == unit])) == 1  # a unit stays whole
    counts = sorted(pd.Series(shuffled.subject).value_counts())
    assert counts == sorted(pd.Series(windows.subject).value_counts())
    original = {f"{s}/{u}": s for s, u in zip(windows.subject, windows.unit, strict=True)}
    moved = np.mean(
        [original[u] != s for s, u in zip(shuffled.subject, shuffled.unit, strict=True)]
    )
    assert moved > 0.5
    again = shuffle_persons(windows, seed=0)
    np.testing.assert_array_equal(again.subject, shuffled.subject)
    assert not np.array_equal(shuffle_persons(windows, seed=1).subject, shuffled.subject)
