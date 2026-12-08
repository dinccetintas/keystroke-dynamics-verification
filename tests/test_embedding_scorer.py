"""Tests for the Phase 2 scorers on embeddings (decision 008, item 1)."""

import numpy as np

from keystroke.verify.embedding import CentroidCosine, MeanEuclidean, transformed_fit

RNG = np.random.default_rng(0)
ENROL = RNG.normal(size=(10, 8))


def test_mean_euclidean_is_minus_mean_distance_to_each_normalised_sample():
    probe = RNG.normal(size=(1, 8))
    unit = ENROL / np.linalg.norm(ENROL, axis=1, keepdims=True)
    p = probe / np.linalg.norm(probe)

    expected = -np.linalg.norm(unit - p, axis=1).mean()

    np.testing.assert_allclose(MeanEuclidean.fit(ENROL).score(probe), [expected])


def test_scores_ignore_vector_length():
    probe = RNG.normal(size=(3, 8))
    template = MeanEuclidean.fit(ENROL)

    np.testing.assert_allclose(template.score(probe), template.score(5 * probe))
    np.testing.assert_allclose(MeanEuclidean.fit(3 * ENROL).score(probe), template.score(probe))


def test_an_enrolment_direction_scores_higher_than_its_opposite():
    for cls in (MeanEuclidean, CentroidCosine):
        template = cls.fit(ENROL)
        centre = ENROL.mean(axis=0, keepdims=True)

        assert template.score(centre)[0] > template.score(-centre)[0]


def test_transformed_fit_applies_the_transform_to_enrolment_and_attempts():
    calls = []

    def transform(rows):
        calls.append(rows.shape)
        return rows[:, :4] * 2

    template = transformed_fit(MeanEuclidean.fit, transform)(ENROL)
    probe = RNG.normal(size=(5, 8))

    np.testing.assert_allclose(
        template.score(probe), MeanEuclidean.fit(ENROL[:, :4] * 2).score(probe[:, :4] * 2)
    )
    assert calls == [(10, 8), (5, 8)]
