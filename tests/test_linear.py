"""Known answers for the linear embeddings of decision 008, item 9 (WCCN and LDA)."""

import numpy as np
import pytest

from keystroke.models.linear import fit_lda, fit_wccn, within_class_covariance


def _classes(n_classes: int = 6, per_class: int = 200, d: int = 5, seed: int = 0):
    """Classes with different means and one shared, correlated within-class noise."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(d, d))
    means = rng.normal(scale=3.0, size=(n_classes, d))
    x = np.vstack([m + rng.normal(size=(per_class, d)) @ mix for m in means])
    y = np.repeat(np.arange(n_classes), per_class)
    return x, y


def test_within_class_covariance_averages_each_class_around_its_own_mean():
    x = np.array([[0.0], [2.0], [10.0], [14.0]])
    y = np.array([0, 0, 1, 1])
    # class 0: variance 1 (biased); class 1: variance 4; mean over classes 2.5
    np.testing.assert_allclose(within_class_covariance(x, y), [[2.5]])


def test_wccn_makes_the_within_class_covariance_the_identity():
    x, y = _classes()
    embedding = fit_wccn(x, y)
    z = embedding.apply(x)
    np.testing.assert_allclose(within_class_covariance(z, y), np.eye(x.shape[1]), atol=1e-10)


def test_wccn_centres_on_the_training_mean():
    x, y = _classes()
    np.testing.assert_allclose(fit_wccn(x, y).apply(x).mean(axis=0), 0.0, atol=1e-10)


def test_wccn_distances_do_not_depend_on_column_scale():
    x, y = _classes()
    scale = np.array([1.0, 10.0, 0.1, 3.0, 7.0])
    a = fit_wccn(x, y).apply(x[:50])
    b = fit_wccn(x * scale, y).apply(x[:50] * scale)
    dist = lambda z: np.linalg.norm(z[:, None] - z[None], axis=2)  # noqa: E731
    np.testing.assert_allclose(dist(a), dist(b), rtol=1e-8)


def test_lda_keeps_classes_minus_one_directions_whitened_within_class():
    x, y = _classes(n_classes=4)
    embedding = fit_lda(x, y)
    z = embedding.apply(x)
    assert z.shape == (len(x), 3)
    np.testing.assert_allclose(within_class_covariance(z, y), np.eye(3), atol=1e-10)


def test_two_class_lda_direction_is_fishers():
    x, y = _classes(n_classes=2)
    direction = fit_lda(x, y).matrix[:, 0]
    w = within_class_covariance(x, y)
    fisher = np.linalg.solve(w, x[y == 1].mean(0) - x[y == 0].mean(0))
    cosine = direction @ fisher / np.linalg.norm(direction) / np.linalg.norm(fisher)
    assert abs(cosine) == pytest.approx(1.0, abs=1e-10)


def test_lda_with_all_directions_equals_wccn_up_to_rotation():
    # d = 5 inputs and 6 classes: C - 1 = 5 directions, nothing dropped.
    x, y = _classes(n_classes=6)
    a, b = fit_lda(x, y).apply(x[:40]), fit_wccn(x, y).apply(x[:40])
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=1e-8)


def test_lda_refuses_more_directions_than_classes_allow():
    x, y = _classes(n_classes=3)
    with pytest.raises(ValueError, match="directions"):
        fit_lda(x, y, n_components=3)
