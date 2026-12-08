"""Tests for the common keystroke parser (decision 006).

Every test feeds a short, hand-written event stream whose correct output is known, so a
failing test names the rule that broke. Times are in seconds.
"""

import math
from collections import Counter

import pytest

from keystroke.data.keystrokes import (
    FLIGHT_MAX,
    HOLD_MAX,
    Event,
    canonical_key,
    key_class,
    parse_events,
)


def down(key, t):
    return Event(t, "down", key)


def up(key, t):
    return Event(t, "up", key)


def run(events):
    """Parse ``events`` and return (segments as plain tuples, counters)."""
    counts = Counter()
    segments = parse_events(events, counts)
    plain = [[(k.key, k.shifted, k.hold, k.flight) for k in seg] for seg in segments]
    return plain, counts


def close(a, b):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-12


def assert_segments(actual, expected):
    assert len(actual) == len(expected), actual
    for seg_a, seg_e in zip(actual, expected, strict=True):
        assert len(seg_a) == len(seg_e), seg_a
        for (ka, sa, ha, fa), (ke, se, he, fe) in zip(seg_a, seg_e, strict=True):
            assert (ka, sa) == (ke, se)
            assert close(ha, he) and close(fa, fe), (ka, ha, fa, he, fe)


NAN = float("nan")


# --- basic representation -------------------------------------------------------------


def test_simple_sequence_gives_hold_and_ud_flight():
    segs, _ = run([down("t", 0.0), up("t", 0.08), down("i", 0.20), up("i", 0.28)])
    assert_segments(segs, [[("t", False, 0.08, NAN), ("i", False, 0.08, 0.12)]])


def test_overlap_keeps_negative_flight_and_press_order():
    # i goes down before t comes up; events arrive in release order to check sorting.
    events = [down("t", 0.0), down("i", 0.05), up("t", 0.08), up("i", 0.13)]
    segs, _ = run(list(reversed(events)))
    assert_segments(segs, [[("t", False, 0.08, NAN), ("i", False, 0.08, -0.03)]])


def test_ties_keep_input_order():
    segs, _ = run([down("a", 0.0), up("a", 0.1), down("b", 0.1), up("b", 0.2)])
    assert [k for k, *_ in segs[0]] == ["a", "b"]
    assert close(segs[0][1][3], 0.0)


# --- modifiers --------------------------------------------------------------------------


def test_shift_is_removed_and_marks_the_key_without_splitting():
    # 5, then Shift+R: the R keystroke keeps r's times; Shift's lead sits in R's flight.
    events = [
        down("5", 0.0),
        up("5", 0.07),
        down("Shift", 0.20),
        down("R", 0.30),
        up("R", 0.39),
        up("Shift", 0.42),
        down("o", 0.50),
        up("o", 0.58),
    ]
    segs, counts = run(events)
    assert_segments(
        segs, [[("5", False, 0.07, NAN), ("r", True, 0.09, 0.23), ("o", False, 0.08, 0.11)]]
    )
    assert counts["modifier_events"] == 2


def test_capslock_is_removed_and_does_not_set_shifted():
    # Its state at the start of a unit is unknown, and the data show it is not tracked
    # reliably (sessions with several CapsLock presses and 1% capitals). Case still counts.
    events = [down("CapsLock", 0.0), up("CapsLock", 0.05)]
    events += [down("a", 0.1), up("a", 0.2), down("B", 0.3), up("b", 0.4)]
    segs, counts = run(events)
    assert [(k, s) for k, s, *_ in segs[0]] == [("a", False), ("b", True)]
    assert counts["modifier_events"] == 2


def test_shortcut_key_is_removed_and_splits():
    events = [down("a", 0.0), up("a", 0.1), down("Control", 0.2), down("v", 0.3)]
    events += [up("v", 0.35), up("Control", 0.4), down("b", 0.5), up("b", 0.6)]
    segs, counts = run(events)
    assert_segments(segs, [[("a", False, 0.1, NAN)], [("b", False, 0.1, NAN)]])
    assert counts["shortcut_removed"] == 1
    assert counts["unpaired_release"] == 0  # the suppressed key's release is not an orphan


# --- pairing ----------------------------------------------------------------------------


def test_pairing_is_case_folded():
    segs, counts = run([down("M", 0.0), up("m", 0.1)])
    assert_segments(segs, [[("m", True, 0.1, NAN)]])  # "M" is a capital: shifted
    assert counts["unpaired_release"] == 0


def test_release_without_press_is_dropped():
    segs, counts = run([up("x", 0.0), down("a", 0.1), up("a", 0.2)])
    assert_segments(segs, [[("a", False, 0.1, NAN)]])
    assert counts["unpaired_release"] == 1


def test_press_without_release_masks_hold_and_next_flight():
    segs, counts = run([down("a", 0.0), down("b", 0.3), up("b", 0.4), down("c", 0.6), up("c", 0.7)])
    assert_segments(
        segs, [[("a", False, NAN, NAN), ("b", False, 0.1, NAN), ("c", False, 0.1, 0.2)]]
    )
    assert counts["unpaired_press"] == 1


# --- auto-repeat and implausible timings ------------------------------------------------


def test_auto_repeat_presses_collapse_into_one_masked_keystroke():
    events = [down("a", 0.0)] + [down("a", 0.55 + 0.03 * i) for i in range(5)] + [up("a", 0.8)]
    events += [down("b", 0.9), up("b", 1.0)]
    segs, counts = run(events)
    assert_segments(segs, [[("a", False, NAN, NAN), ("b", False, 0.1, NAN)]])
    assert counts["auto_repeat"] == 5
    assert counts["hold_masked"] == 1


def test_hold_above_limit_is_masked_without_split():
    hold = HOLD_MAX + 0.01
    segs, _ = run([down("a", 0.0), up("a", hold), down("b", 1.0), up("b", 1.1)])
    assert_segments(segs, [[("a", False, NAN, NAN), ("b", False, 0.1, NAN)]])


def test_hold_at_limit_is_kept():
    segs, _ = run([down("a", 0.0), up("a", HOLD_MAX)])
    assert close(segs[0][0][2], HOLD_MAX)


def test_zero_hold_is_removed_and_splits():
    events = [down("a", 0.0), up("a", 0.1), down("b", 0.2), up("b", 0.2)]
    events += [down("c", 0.3), up("c", 0.4)]
    segs, counts = run(events)
    assert_segments(segs, [[("a", False, 0.1, NAN)], [("c", False, 0.1, NAN)]])
    assert counts["hold_nonpositive"] == 1


def test_character_case_marks_shifted_even_without_a_shift_event():
    segs, _ = run([down("A", 0.0), up("a", 0.1)])
    assert_segments(segs, [[("a", True, 0.1, NAN)]])


def test_pause_above_limit_splits():
    gap = FLIGHT_MAX + 0.5
    segs, counts = run([down("a", 0.0), up("a", 0.1), down("b", 0.1 + gap), up("b", 0.2 + gap)])
    assert_segments(segs, [[("a", False, 0.1, NAN)], [("b", False, 0.1, NAN)]])
    assert counts["pause_split"] == 1


def test_pause_after_unknown_release_still_splits():
    # a never comes up; b arrives far later than any typing rhythm.
    segs, _ = run([down("a", 0.0), down("b", 20.0), up("b", 20.1)])
    assert len(segs) == 2


# --- editing keys and breaks -------------------------------------------------------------


def test_backspace_removes_the_typo_and_splits():
    events = [down("a", 0.0), up("a", 0.1), down("x", 0.2), up("x", 0.3)]
    events += [down("Backspace", 0.5), up("Backspace", 0.6), down("b", 0.8), up("b", 0.9)]
    segs, counts = run(events)
    assert_segments(segs, [[("a", False, 0.1, NAN)], [("b", False, 0.1, NAN)]])
    assert counts["typo_removed"] == 1 and counts["edit_split"] == 1


def test_arrow_splits_without_removing():
    events = [down("a", 0.0), up("a", 0.1), down("ArrowLeft", 0.2), up("ArrowLeft", 0.3)]
    events += [down("b", 0.4), up("b", 0.5)]
    segs, _ = run(events)
    assert_segments(segs, [[("a", False, 0.1, NAN)], [("b", False, 0.1, NAN)]])


def test_break_event_splits():
    events = [down("a", 0.0), up("a", 0.1), Event(0.2, "break", ""), down("b", 0.3), up("b", 0.4)]
    segs, counts = run(events)
    assert len(segs) == 2 and counts["break_split"] == 1
    assert math.isnan(segs[1][0][3])  # no flight across the break


def test_backspace_after_a_split_removes_the_last_kept_key():
    # "ab", Backspace, Backspace, "c": both letters were deleted, though "a" sits in a
    # segment that the first Backspace already closed.
    events = [down("a", 0.0), up("a", 0.1), down("b", 0.2), up("b", 0.3)]
    events += [down("Backspace", 0.5), up("Backspace", 0.6)]
    events += [down("Backspace", 0.8), up("Backspace", 0.9), down("c", 1.0), up("c", 1.1)]
    segs, counts = run(events)
    assert_segments(segs, [[("c", False, 0.1, NAN)]])
    assert counts["typo_removed"] == 2


def test_command_backspace_removes_the_last_word():
    # "xy zw", then Ctrl+Backspace deletes the word "zw", not only "w".
    events = [e for i, k in enumerate("xy zw") for e in (down(k, 0.2 * i), up(k, 0.2 * i + 0.1))]
    events += [down("Control", 1.0), down("Backspace", 1.1), up("Backspace", 1.2)]
    events += [up("Control", 1.3), down("a", 1.5), up("a", 1.6)]
    segs, counts = run(events)
    assert [[k for k, *_ in seg] for seg in segs] == [["x", "y", "Space"], ["a"]]
    assert counts["typo_removed"] == 2 and counts["shortcut_removed"] == 0


# --- key vocabulary ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "key", "shifted_char"),
    [
        ("R", "r", True),
        ("r", "r", False),
        ("!", "1", True),
        ("?", "/", True),
        (" ", "Space", False),
        ("Unidentified", "UNK", False),
        ("Enter", "Enter", False),
    ],
)
def test_canonical_key(raw, key, shifted_char):
    assert canonical_key(raw) == (key, shifted_char)


@pytest.mark.parametrize(
    ("key", "cls"),
    [
        ("a", "content"),
        ("Space", "content"),
        ("Enter", "content"),
        ("UNK", "content"),
        ("Shift", "shift"),
        ("AltGraph", "shift"),
        ("CapsLock", "ignore"),
        ("Control", "command"),
        ("Meta", "command"),
        ("NumLock", "ignore"),
        ("Backspace", "edit"),
        ("ArrowLeft", "edit"),
        ("F11", "edit"),
        ("MediaPlayPause", "edit"),
    ],
)
def test_key_class(key, cls):
    assert key_class(key) == cls


def test_stuck_command_key_affects_only_the_next_key():
    # Meta goes down and its release is never seen (focus left the page): one shortcut only.
    events = [down("Meta", 0.0), down("r", 0.1), up("r", 0.2)]
    events += [down("a", 0.5), up("a", 0.6), down("b", 0.7), up("b", 0.8)]
    segs, counts = run(events)
    assert_segments(segs, [[("a", False, 0.1, NAN), ("b", False, 0.1, 0.1)]])
    assert counts["shortcut_removed"] == 1


def test_command_held_across_two_keys_removes_both():
    # Ctrl+C then Ctrl+V without letting Ctrl go: neither letter is text.
    events = [down("x", 0.0), up("x", 0.1), down("Control", 0.2)]
    events += [down("c", 0.3), up("c", 0.35), down("v", 0.5), up("v", 0.55), up("Control", 0.6)]
    events += [down("b", 0.8), up("b", 0.9)]
    segs, counts = run(events)
    assert_segments(segs, [[("x", False, 0.1, NAN)], [("b", False, 0.1, NAN)]])
    assert counts["shortcut_removed"] == 2


def test_auto_repeated_command_key_lasts_until_its_release():
    events = [down("Control", 0.0)] + [down("Control", 0.55 + 0.03 * i) for i in range(3)]
    events += [down("v", 0.7), up("v", 0.75), up("Control", 0.8), down("b", 1.0), up("b", 1.1)]
    segs, counts = run(events)
    assert_segments(segs, [[("b", False, 0.1, NAN)]])
    assert counts["shortcut_removed"] == 1


def test_command_release_lost_before_a_later_press_is_one_shot():
    # Meta's first release is lost; much later Meta is pressed and released again.
    # The later release must not turn all the typing in between into shortcuts.
    events = [down("Meta", 0.0), down("r", 0.1), up("r", 0.2)]
    events += [down("a", 0.5), up("a", 0.6), down("b", 0.7), up("b", 0.8)]
    events += [down("Meta", 3.0), up("Meta", 3.1), down("c", 3.3), up("c", 3.4)]
    segs, counts = run(events)
    assert [[k for k, *_ in seg] for seg in segs] == [["a", "b", "c"]]
    assert counts["shortcut_removed"] == 1


def test_stuck_command_key_is_used_up_by_an_edit_key():
    events = [down("Control", 0.0), down("ArrowLeft", 0.1), up("ArrowLeft", 0.2)]
    events += [down("a", 0.5), up("a", 0.6)]
    segs, counts = run(events)
    assert_segments(segs, [[("a", False, 0.1, NAN)]])
    assert counts["shortcut_removed"] == 0


def test_rows_with_pair_ids_are_not_paired_again():
    # Aalto rows are already keystrokes. Row 1 of "l" has a late release (2.5 s) that
    # overlaps row 2 of "l": both stay, row 1's implausible hold is masked.
    rows = [("h", 1.0, 1.1, 0), ("l", 1.2, 2.5, 1), ("l", 1.3, 1.38, 2), ("o", 1.5, 1.6, 3)]
    events = [e for k, p, r, i in rows for e in (Event(p, "down", k, i), Event(r, "up", k, i))]
    segs, counts = run(events)
    assert_segments(segs, [[("h", False, 0.1, NAN), ("l", False, NAN, 0.1),
                            ("l", False, 0.08, NAN), ("o", False, 0.1, 0.12)]])  # fmt: skip
    assert counts["auto_repeat"] == 0 and counts["unpaired_release"] == 0
