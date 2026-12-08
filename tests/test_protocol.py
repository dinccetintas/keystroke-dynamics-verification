"""Tests for the brief's Part 4 protocol: which rows build a template and which test it."""

import pandas as pd
import pytest

# Imported as a module: a bare `test_rows` name here would be collected by pytest as a test.
from keystroke.eval import protocol
from keystroke.eval.protocol import ENROLL_KS, enrolment_rows

GROUP = [f"s{i:03d}" for i in range(2, 19)]  # 17 subjects, like a validation half or eval


def attempts(subjects):
    """All 8 x 50 attempts per subject, with a unique row id to check overlaps."""
    rows = [(s, session, rep) for s in subjects for session in range(1, 9) for rep in range(1, 51)]
    table = pd.DataFrame(rows, columns=["subject", "sessionIndex", "rep"])
    table["row_id"] = range(len(table))
    return table


TABLE = attempts(GROUP + ["s090", "s091"])  # two subjects outside the group


def test_enrolment_k200_is_own_sessions_1_to_4():
    rows = enrolment_rows(TABLE, "s005", 200)

    assert len(rows) == 200
    assert set(rows["subject"]) == {"s005"}
    assert set(rows["sessionIndex"]) == {1, 2, 3, 4}


def test_enrolment_k10_is_own_session_1_reps_1_to_10():
    rows = enrolment_rows(TABLE, "s005", 10)

    assert len(rows) == 10
    assert set(rows["sessionIndex"]) == {1}
    assert sorted(rows["rep"]) == list(range(1, 11))


def test_other_enrolment_sizes_are_rejected():
    with pytest.raises(ValueError):
        enrolment_rows(TABLE, "s005", 50)


def test_genuine_test_is_own_sessions_5_to_8():
    rows = protocol.test_rows(TABLE, "s005", GROUP)
    genuine = rows[rows["label"] == 1]

    assert len(genuine) == 200
    assert set(genuine["attempt_subject"]) == {"s005"}
    assert set(genuine["sessionIndex"]) == {5, 6, 7, 8}


def test_impostors_are_the_other_group_members_reps_1_to_10_of_sessions_5_to_8():
    rows = protocol.test_rows(TABLE, "s005", GROUP)
    impostor = rows[rows["label"] == 0]

    assert len(impostor) == 16 * 40
    assert set(impostor["attempt_subject"]) == set(GROUP) - {"s005"}
    assert set(impostor["sessionIndex"]) == {5, 6, 7, 8}
    assert set(impostor["rep"]) == set(range(1, 11))
    assert (impostor.groupby("attempt_subject").size() == 40).all()


def test_subjects_outside_the_group_never_appear():
    """In dev-CV the training half is in the table but must not supply impostors."""
    rows = protocol.test_rows(TABLE, "s005", GROUP)

    assert not set(rows["attempt_subject"]) & {"s090", "s091"}


def test_template_and_test_never_share_a_row():
    for k in ENROLL_KS:
        for subject in GROUP:
            enrol = set(enrolment_rows(TABLE, subject, k)["row_id"])
            test = set(protocol.test_rows(TABLE, subject, GROUP)["row_id"])
            assert not enrol & test


def test_claimed_subject_must_be_in_the_group():
    with pytest.raises(ValueError):
        protocol.test_rows(TABLE, "s090", GROUP)


def test_17_subjects_give_28560_rows_over_both_enrolment_sizes():
    total = sum(len(protocol.test_rows(TABLE, s, GROUP)) for _ in ENROLL_KS for s in GROUP)

    assert ENROLL_KS == (10, 200)
    assert total == 17 * 840 * 2 == 28_560
