"""Tests for the Killourhy & Maxion (2009) check: their protocol, their EER, their detectors.

Used only for predictions P1 and P2 (decision 001). Ported from the authors' R script,
https://www.cs.cmu.edu/~keystroke/evaluation-script.R
"""

import numpy as np
import pandas as pd
import pytest

from keystroke.eval.km import interpolated_eer, km_rows
from keystroke.verify.classic import Euclidean, Mahalanobis, Manhattan


def test_interpolated_eer_on_a_hand_computed_roc():
    """Anomaly scores: users 1, 2, 3; impostors 2.5, 4.

    Walking the threshold down, (miss, false alarm) goes (1, 0), (1/2, 0), (1/2, 1/3),
    (0, 1/3), ... The crossing lies on the segment from (1/2, 1/3) to (0, 1/3): EER 1/3.
    """
    eer = interpolated_eer(user=np.array([1.0, 2.0, 3.0]), impostor=np.array([2.5, 4.0]))

    assert eer == pytest.approx(1 / 3)


def test_interpolated_eer_is_zero_when_impostors_are_all_more_anomalous():
    assert interpolated_eer(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0


def test_interpolated_eer_is_one_when_users_are_all_more_anomalous():
    assert interpolated_eer(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0


def attempts(subjects):
    rows = [(s, session, rep) for s in subjects for session in range(1, 9) for rep in range(1, 51)]
    table = pd.DataFrame(rows, columns=["subject", "sessionIndex", "rep"])
    table["row_id"] = range(len(table))
    return table


def test_km_rows_follow_the_published_protocol():
    table = attempts(["a", "b", "c", "d"])

    train, user, impostor = km_rows(table, "b")

    assert len(train) == 200 and set(train["subject"]) == {"b"}
    assert set(train["sessionIndex"]) == {1, 2, 3, 4}
    assert len(user) == 200 and set(user["sessionIndex"]) == {5, 6, 7, 8}
    assert set(impostor["subject"]) == {"a", "c", "d"}
    assert len(impostor) == 3 * 5
    assert set(impostor["sessionIndex"]) == {1} and set(impostor["rep"]) == set(range(1, 6))


def test_distances_on_a_hand_example():
    train = np.array([[0.0, 0.0], [2.0, 4.0]])  # mean (1, 2)
    test = np.array([[2.0, 4.0]])  # difference (1, 2)

    assert Manhattan.fit(train).score(test)[0] == pytest.approx(-3.0)
    assert Euclidean.fit(train).score(test)[0] == pytest.approx(-5.0)  # squared, as in R


def test_mahalanobis_ignores_a_rescaled_feature():
    rng = np.random.default_rng(0)
    train, test = rng.normal(size=(200, 5)), rng.normal(size=(10, 5))
    scale = np.array([1.0, 1.0, 1000.0, 1.0, 1.0])

    np.testing.assert_allclose(
        Mahalanobis.fit(train).score(test), Mahalanobis.fit(train * scale).score(test * scale)
    )


def test_mahalanobis_survives_exactly_dependent_features():
    """CMU's UD = DD - H, so the covariance is singular; the pseudo-inverse must cope."""
    rng = np.random.default_rng(0)
    hold, down_down = rng.uniform(0.05, 0.2, 300), rng.uniform(0.1, 0.5, 300)
    data = np.column_stack([hold, down_down, down_down - hold])
    train, test = data[:200], data[200:]

    scores = Mahalanobis.fit(train).score(test)

    assert np.isfinite(scores).all()
    # Dropping the dependent column loses no information, so the distance is unchanged.
    np.testing.assert_allclose(scores, Mahalanobis.fit(train[:, :2]).score(test[:, :2]))


def test_all_detectors_follow_higher_is_more_genuine():
    train = np.random.default_rng(1).normal(size=(200, 3))
    near, far = np.zeros((1, 3)), np.full((1, 3), 5.0)

    for detector in (Euclidean, Manhattan, Mahalanobis):
        template = detector.fit(train)
        assert template.score(near)[0] > template.score(far)[0]
