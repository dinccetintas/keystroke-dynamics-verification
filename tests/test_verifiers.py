"""Tests for the Phase 3 verifiers and score normalisation (decision 018)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from keystroke.eval.cohort import background_rows, cohort_enrolment_rows, cohort_rows
from keystroke.verify.normalise import normalised_fit
from keystroke.verify.oneclass import CentroidEuclidean, NearestNeighbour, ShrunkScaled
from keystroke.verify.twoclass import LogisticVerifier

RNG = np.random.default_rng(0)
ENROL = RNG.normal(size=(10, 6)) * np.array([0.3, 0.5, 1.0, 1.5, 2.0, 3.0]) + 1.0
PROBE = RNG.normal(size=(40, 6)) * 1.5 + 1.0


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --- one-class --------------------------------------------------------------------------


def test_nearest_neighbour_is_minus_distance_to_the_closest_unit_enrolment_point():
    expected = -np.min(
        np.linalg.norm(_unit(PROBE)[:, None, :] - _unit(ENROL)[None, :, :], axis=2), axis=1
    )
    np.testing.assert_allclose(NearestNeighbour.fit(ENROL).score(PROBE), expected)


def test_an_enrolment_point_scores_zero_distance_under_nearest_neighbour():
    np.testing.assert_allclose(NearestNeighbour.fit(ENROL).score(ENROL[:3]), 0.0, atol=1e-12)


def test_centroid_euclidean_keeps_vector_length():
    template = CentroidEuclidean.fit(ENROL)
    centre = ENROL.mean(axis=0)
    np.testing.assert_allclose(template.score(PROBE), -np.linalg.norm(PROBE - centre, axis=1))
    assert not np.allclose(template.score(PROBE), template.score(2 * PROBE))


def test_shrunk_scale_formula():
    n0 = 10
    k = len(ENROL)
    centre = ENROL.mean(axis=0)
    variance = ((ENROL - centre) ** 2).mean(axis=0)  # biased, as WCCN
    sigma = np.sqrt((k * variance + n0) / (k + n0))
    expected = -np.linalg.norm((PROBE - centre) / sigma, axis=1)

    np.testing.assert_allclose(ShrunkScaled.fit(ENROL, n0=n0).score(PROBE), expected)


def test_infinite_shrinkage_ranks_like_centroid_euclidean():
    shrunk = ShrunkScaled.fit(ENROL, n0=1e12).score(PROBE)
    plain = CentroidEuclidean.fit(ENROL).score(PROBE)
    assert spearmanr(shrunk, plain).statistic == pytest.approx(1.0)


def test_zero_shrinkage_uses_the_person_spread_only():
    centre = ENROL.mean(axis=0)
    sigma = np.sqrt(((ENROL - centre) ** 2).mean(axis=0))
    expected = -np.linalg.norm((PROBE - centre) / sigma, axis=1)
    np.testing.assert_allclose(ShrunkScaled.fit(ENROL, n0=0).score(PROBE), expected)


def test_zero_shrinkage_floors_a_zero_spread():
    flat = ENROL.copy()
    flat[:, 0] = 1.0
    scores = ShrunkScaled.fit(flat, n0=0).score(PROBE)
    assert np.all(np.isfinite(scores))


# --- two-class --------------------------------------------------------------------------

BACKGROUND = RNG.normal(size=(200, 6)) * 1.5


def test_logistic_verifier_is_deterministic_and_prefers_the_enrolment_side():
    first = LogisticVerifier.fit(ENROL, BACKGROUND)
    second = LogisticVerifier.fit(ENROL, BACKGROUND)
    np.testing.assert_array_equal(first.score(PROBE), second.score(PROBE))
    assert first.score(ENROL).mean() > first.score(BACKGROUND).mean()


def test_logistic_score_is_the_linear_decision_function():
    template = LogisticVerifier.fit(ENROL, BACKGROUND)
    np.testing.assert_allclose(
        template.score(PROBE), PROBE @ template.coef + template.intercept, rtol=1e-12
    )


def test_logistic_uses_balanced_class_weights_and_c_one():
    from sklearn.linear_model import LogisticRegression

    x = np.vstack([ENROL, BACKGROUND])
    y = np.r_[np.ones(len(ENROL)), np.zeros(len(BACKGROUND))]
    reference = LogisticRegression(C=1.0, class_weight="balanced", max_iter=10_000).fit(x, y)
    template = LogisticVerifier.fit(ENROL, BACKGROUND)
    np.testing.assert_allclose(template.coef, reference.coef_[0], rtol=1e-6, atol=1e-8)
    assert template.intercept == pytest.approx(reference.intercept_[0], rel=1e-6)


# --- normalisation ----------------------------------------------------------------------

COHORT = RNG.normal(size=(120, 6)) * 1.5 + 0.5
COHORT_TEMPLATES = {10: [CentroidEuclidean.fit(RNG.normal(size=(10, 6)) + 0.3) for _ in range(5)]}


def _fit(mode):
    return normalised_fit(CentroidEuclidean.fit, mode, COHORT, COHORT_TEMPLATES)


def test_z_norm_is_an_increasing_affine_map_of_the_raw_score():
    raw = CentroidEuclidean.fit(ENROL)
    cohort_scores = raw.score(COHORT)
    expected = (raw.score(PROBE) - cohort_scores.mean()) / cohort_scores.std()
    z = _fit("z")(ENROL).score(PROBE)

    np.testing.assert_allclose(z, expected)
    # P47: the order of one template's scores is unchanged, so per-subject AUC is too.
    np.testing.assert_array_equal(np.argsort(z), np.argsort(raw.score(PROBE)))


def test_t_norm_uses_each_attempt_against_the_cohort_templates_of_the_same_size():
    raw = CentroidEuclidean.fit(ENROL).score(PROBE)
    cohort = np.stack([t.score(PROBE) for t in COHORT_TEMPLATES[10]])
    expected = (raw - cohort.mean(axis=0)) / cohort.std(axis=0)
    np.testing.assert_allclose(_fit("t")(ENROL).score(PROBE), expected)


def test_s_norm_is_the_mean_of_z_and_t():
    z = _fit("z")(ENROL).score(PROBE)
    t = _fit("t")(ENROL).score(PROBE)
    np.testing.assert_allclose(_fit("s")(ENROL).score(PROBE), (z + t) / 2)


def test_t_norm_refuses_an_enrolment_size_without_cohort_templates():
    with pytest.raises(ValueError, match="cohort templates"):
        _fit("t")(ENROL[:7])


def test_unknown_normalisation_is_refused():
    with pytest.raises(ValueError, match="mode"):
        normalised_fit(CentroidEuclidean.fit, "q", COHORT, COHORT_TEMPLATES)


# --- cohort and background rows (leakage) -----------------------------------------------


def _table(subjects):
    rows = [
        {"subject": s, "sessionIndex": session, "rep": rep}
        for s in subjects
        for session in range(1, 9)
        for rep in range(1, 51)
    ]
    return pd.DataFrame(rows)


TABLE = _table(["s002", "s003", "s005", "s007"])


def test_cohort_rows_are_sessions_5_to_8_reps_1_to_10_of_training_subjects():
    rows = cohort_rows(TABLE, train=["s002", "s003"], val=["s005", "s007"])
    assert set(rows["subject"]) == {"s002", "s003"}
    assert set(rows["sessionIndex"]) == {5, 6, 7, 8}
    assert set(rows["rep"]) == set(range(1, 11))
    assert len(rows) == 2 * 40


def test_background_rows_are_sessions_1_to_4_reps_1_to_10_and_disjoint_from_the_cohort():
    background = background_rows(TABLE, train=["s002", "s003"], val=["s005", "s007"])
    cohort = cohort_rows(TABLE, train=["s002", "s003"], val=["s005", "s007"])
    assert set(background["sessionIndex"]) == {1, 2, 3, 4}
    assert set(background["rep"]) == set(range(1, 11))
    assert len(background) == 2 * 40
    keys = ["subject", "sessionIndex", "rep"]
    assert background[keys].merge(cohort[keys]).empty


def test_cohort_enrolment_rows_follow_the_protocol_per_k():
    train, val = ["s002", "s003"], ["s005", "s007"]
    ten = cohort_enrolment_rows(TABLE, "s002", 10, train, val)
    assert set(ten["sessionIndex"]) == {1} and set(ten["rep"]) == set(range(1, 11))
    assert len(cohort_enrolment_rows(TABLE, "s002", 200, train, val)) == 200


@pytest.mark.parametrize("subject", ["s005", "s999"])
def test_cohort_enrolment_refuses_a_validation_or_unknown_subject(subject):
    with pytest.raises(ValueError, match="training subject"):
        cohort_enrolment_rows(TABLE, subject, 10, ["s002", "s003"], ["s005", "s007"])


@pytest.mark.parametrize("builder", [cohort_rows, background_rows])
def test_a_validation_subject_is_refused(builder):
    with pytest.raises(ValueError, match="validation"):
        builder(TABLE, train=["s002", "s005"], val=["s005", "s007"])
