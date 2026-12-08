"""Tests for restricting a verifier to a subset of the timing columns."""

import numpy as np
import pytest

from keystroke.verify.baseline import ScaledManhattan
from keystroke.verify.columns import column_subset

RNG = np.random.default_rng(0)
ENROL = RNG.uniform(0.05, 0.5, (10, 31))
TEST = RNG.uniform(0.05, 0.5, (40, 31))


def test_subset_scores_equal_fitting_on_the_kept_columns():
    keep = [0, 3, 7, 30]

    wrapped = column_subset(ScaledManhattan.fit, keep)(ENROL)
    direct = ScaledManhattan.fit(ENROL[:, keep])

    np.testing.assert_array_equal(wrapped.score(TEST), direct.score(TEST[:, keep]))


def test_keeping_every_column_changes_nothing():
    wrapped = column_subset(ScaledManhattan.fit, list(range(31)))(ENROL)

    # A column-indexed copy can sum in a different order: equal up to float rounding.
    np.testing.assert_allclose(
        wrapped.score(TEST), ScaledManhattan.fit(ENROL).score(TEST), rtol=1e-12
    )


def test_dropped_columns_do_not_affect_the_score():
    keep = list(range(28))
    changed = TEST.copy()
    changed[:, 28:] = 99.0

    template = column_subset(ScaledManhattan.fit, keep)(ENROL)

    np.testing.assert_array_equal(template.score(TEST), template.score(changed))


@pytest.mark.parametrize("keep", [[], [0, 0], [31]])
def test_invalid_column_lists_are_refused(keep):
    with pytest.raises(ValueError):
        column_subset(ScaledManhattan.fit, keep)(ENROL)
