"""Tests for converting CMU rows into the common keystroke representation and back.

The round trip is the contract that lets one encoder read CMU and the external sources:
a CMU row becomes 11 keystrokes and must come back as the same 31 features (P6).
Property tests use Hypothesis to check it on generated rows, not only on hand-picked ones.
"""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from keystroke.data.cmu_keystrokes import (
    CMU_KEYS,
    KEYSTROKE_COLUMNS,
    TIMING_COLUMNS,
    cmu_to_keystrokes,
    keystrokes_to_cmu,
)
from keystroke.data.download import CMU_PATH


def make_rows(holds, flights):
    """CMU-shaped frame from per-row lists of 11 holds and 10 UD flights."""
    records = []
    for i, (h, ud) in enumerate(zip(holds, flights, strict=True)):
        row = {"subject": "s002", "sessionIndex": 1, "rep": i + 1}
        names = [name for name, _, _ in CMU_KEYS]
        for j, name in enumerate(names):
            row[f"H.{name}"] = h[j]
            if j:
                prev = names[j - 1]
                row[f"DD.{prev}.{name}"] = h[j - 1] + ud[j - 1]
                row[f"UD.{prev}.{name}"] = ud[j - 1]
        records.append(row)
    return pd.DataFrame(records)[["subject", "sessionIndex", "rep", *TIMING_COLUMNS]]


def test_timing_columns_match_the_cmu_header_order():
    assert TIMING_COLUMNS[:4] == ["H.period", "DD.period.t", "UD.period.t", "H.t"]
    assert TIMING_COLUMNS[-1] == "H.Return"
    assert len(TIMING_COLUMNS) == 31


def test_one_row_becomes_eleven_keystrokes_with_cmu_keys():
    rows = make_rows([[0.1] * 11], [[0.2] * 10])
    ks = cmu_to_keystrokes(rows)
    assert list(ks.columns) == KEYSTROKE_COLUMNS
    assert len(ks) == 11
    assert ks.key.tolist() == [".", "t", "i", "e", "5", "r", "o", "a", "n", "l", "Enter"]
    assert ks.shifted.tolist() == [False] * 5 + [True] + [False] * 5
    assert math.isnan(ks.flight.iloc[0])
    assert ks.t_press.iloc[0] == 0.0
    assert ks.t_press.iloc[1] == pytest.approx(0.3)  # DD = H + UD
    assert (ks.source == "cmu").all() and (ks.segment == 0).all()


def test_negative_ud_survives_the_round_trip():
    holds = [[0.1] * 11]
    flights = [[-0.03] + [0.2] * 9]
    rows = make_rows(holds, flights)
    back = keystrokes_to_cmu(cmu_to_keystrokes(rows))
    assert back["UD.period.t"].iloc[0] == pytest.approx(-0.03)


positive = st.floats(min_value=0.001, max_value=2.0, allow_nan=False)
flight = st.floats(min_value=-0.3, max_value=30.0, allow_nan=False)


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.lists(positive, min_size=11, max_size=11), st.lists(flight, min_size=10, max_size=10)
        ),
        min_size=1,
        max_size=5,
    )
)
def test_round_trip_reproduces_all_31_features(rows):
    frame = make_rows([h for h, _ in rows], [f for _, f in rows])
    back = keystrokes_to_cmu(cmu_to_keystrokes(frame))
    np.testing.assert_allclose(
        back[TIMING_COLUMNS].to_numpy(), frame[TIMING_COLUMNS].to_numpy(), rtol=0, atol=1e-9
    )
    assert back[["subject", "sessionIndex", "rep"]].equals(
        frame[["subject", "sessionIndex", "rep"]]
    )


@settings(max_examples=100, deadline=None)
@given(st.lists(positive, min_size=11, max_size=11), st.lists(flight, min_size=10, max_size=10))
def test_keystroke_invariants(holds, flights):
    ks = cmu_to_keystrokes(make_rows([holds], [flights]))
    assert (ks.hold > 0).all()
    dd = ks.hold.shift(1) + ks.flight  # DD = H(previous) + UD
    np.testing.assert_allclose(dd.iloc[1:], np.diff(ks.t_press), atol=1e-9)


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_round_trip_on_the_development_subjects():
    from keystroke.data.cmu import load_cmu

    dev = load_cmu(CMU_PATH)  # development subjects only (evaluation lock)
    back = keystrokes_to_cmu(cmu_to_keystrokes(dev))
    error = np.abs(back[TIMING_COLUMNS].to_numpy() - dev[TIMING_COLUMNS].to_numpy()).max()
    assert error < 1e-9
