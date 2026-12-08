"""Known answers for E1's two missing-value rules (decision 017)."""

import numpy as np

from keystroke.models.impute import ConditionalMean, mean_fill


def test_mean_fill_writes_zero_and_leaves_observed_values():
    z = np.array([[1.0, np.nan, -2.0], [np.nan, np.nan, 0.5]])
    np.testing.assert_array_equal(mean_fill(z), [[1.0, 0.0, -2.0], [0.0, 0.0, 0.5]])


def test_conditional_mean_of_a_known_gaussian():
    imputer = ConditionalMean(mean=np.zeros(2), cov=np.array([[1.0, 0.8], [0.8, 1.0]]))
    out = imputer.apply(np.array([[np.nan, 2.0], [-1.0, np.nan]]))
    np.testing.assert_allclose(out, [[1.6, 2.0], [-1.0, -0.8]])


def test_conditional_mean_uses_every_observed_value():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4))
    cov = a @ a.T + np.eye(4)
    mean = rng.normal(size=4)
    imputer = ConditionalMean(mean=mean, cov=cov)
    x = np.array([[np.nan, 0.3, np.nan, -1.2]])
    m, o = [0, 2], [1, 3]
    expected = mean[m] + cov[np.ix_(m, o)] @ np.linalg.solve(cov[np.ix_(o, o)], x[0, o] - mean[o])
    np.testing.assert_allclose(imputer.apply(x)[0, m], expected)
    np.testing.assert_array_equal(imputer.apply(x)[0, o], x[0, o])


def test_rows_without_missing_values_are_unchanged_and_all_missing_get_the_mean():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 3))
    imputer = ConditionalMean.fit(train)
    x = np.vstack([train[:5], np.full((1, 3), np.nan)])
    out = imputer.apply(x)
    np.testing.assert_array_equal(out[:5], train[:5])
    np.testing.assert_allclose(out[5], train.mean(axis=0))


def test_fit_uses_the_training_mean_and_covariance():
    rng = np.random.default_rng(2)
    train = rng.normal(size=(200, 3))
    imputer = ConditionalMean.fit(train)
    np.testing.assert_allclose(imputer.mean, train.mean(axis=0))
    np.testing.assert_allclose(imputer.cov, np.cov(train, rowvar=False, bias=True))
