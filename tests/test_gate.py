"""The sanity gate of decisions 007 and 011 on synthetic windows with known answers."""

import numpy as np
import pytest

from keystroke.eval.gate import ENROL, gate_auc, gate_trials, gate_users
from keystroke.models.windows import WINDOW, Windows


def _windows(n_users: int = 6, units: int = 4, per_unit: int = 4) -> Windows:
    """Users u0.., each with ``units`` units of ``per_unit`` windows, listed user by user."""
    subject, unit = [], []
    for u in range(n_users):
        for s in range(units):
            subject += [f"u{u}"] * per_unit
            unit += [f"s{s}"] * per_unit
    n = len(subject)
    return Windows(
        subject=np.array(subject),
        unit=np.array(unit),
        key=np.zeros((n, WINDOW), dtype=np.int64),
        shifted=np.zeros((n, WINDOW), dtype=bool),
        hold=np.zeros((n, WINDOW)),
        flight=np.zeros((n, WINDOW - 1)),
    )


def test_enrolment_is_the_first_ten_windows_and_genuine_skips_their_units():
    w = _windows()
    trials = gate_trials(w, ["u0", "u1", "u2"], n_impostors=2, seed=0)
    first = trials["u1"]
    own = np.flatnonzero(w.subject == "u1")
    np.testing.assert_array_equal(first.enrol, own[:ENROL])
    # 10 enrolment windows touch units s0, s1, s2 (4 + 4 + 2); only s3 is left for genuine tests
    np.testing.assert_array_equal(first.genuine, own[12:])
    assert set(w.unit[first.genuine]) == {"s3"}


def test_impostors_are_other_users_first_ten_windows():
    w = _windows()
    trials = gate_trials(w, ["u0", "u1", "u2", "u3"], n_impostors=2, seed=0)
    imp = trials["u0"].impostor
    assert len(imp) == 2 * ENROL
    owners = set(w.subject[imp])
    assert len(owners) == 2 and "u0" not in owners
    for owner in owners:
        np.testing.assert_array_equal(
            imp[w.subject[imp] == owner], np.flatnonzero(w.subject == owner)[:ENROL]
        )


def test_trials_are_seeded():
    w = _windows()
    users = ["u0", "u1", "u2", "u3", "u4"]
    a, b = gate_trials(w, users, 2, seed=3), gate_trials(w, users, 2, seed=3)
    assert all(np.array_equal(a[u].impostor, b[u].impostor) for u in users)


def test_a_user_without_genuine_tests_is_left_out():
    w = _windows(units=3)  # 12 windows: enrolment touches all 3 units
    assert gate_trials(w, ["u0", "u1", "u2"], n_impostors=1, seed=0) == {}


def test_gate_users_draws_a_seeded_sorted_sample():
    w = _windows(n_users=6)
    users = gate_users(w, 3, seed=1)
    assert len(users) == 3 and users == sorted(users)
    assert users == gate_users(w, 3, seed=1)
    with pytest.raises(ValueError, match="users"):
        gate_users(w, 7, seed=1)


def test_gate_users_with_one_seed_are_nested_across_sizes():
    w = _windows(n_users=6)
    small, large = gate_users(w, 2, seed=7), gate_users(w, 5, seed=7)
    assert set(small) <= set(large)


def test_auc_is_one_for_identity_embeddings_and_half_for_constant_ones():
    w = _windows()
    trials = gate_trials(w, [f"u{i}" for i in range(6)], n_impostors=3, seed=0)
    one_hot = np.eye(6)[[int(s[1:]) for s in w.subject]]
    assert gate_auc(one_hot, trials) == pytest.approx(1.0)
    assert gate_auc(np.ones((len(w), 4)), trials) == pytest.approx(0.5)
