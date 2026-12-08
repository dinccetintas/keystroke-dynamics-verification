"""Tests for the A/A arm: a template fitted on enrolment rows resampled with replacement."""

import numpy as np
import pandas as pd
import pytest

from keystroke.eval.aa import noise_floor, resampled_fit
from keystroke.verify.baseline import ScaledManhattan

ENROL = np.random.default_rng(0).uniform(0.05, 0.5, (200, 31))


def test_same_seed_gives_the_same_sequence_of_templates():
    first, second = (
        resampled_fit(ScaledManhattan.fit, seed=1),
        resampled_fit(ScaledManhattan.fit, seed=1),
    )

    for _ in range(3):
        np.testing.assert_array_equal(first(ENROL).mean, second(ENROL).mean)


def test_different_seeds_give_different_templates():
    a = resampled_fit(ScaledManhattan.fit, seed=1)(ENROL)
    b = resampled_fit(ScaledManhattan.fit, seed=2)(ENROL)

    assert not np.array_equal(a.mean, b.mean)


def test_template_is_built_from_enrolment_rows_only_with_repeats():
    """Resampling keeps the row count and only reuses rows that were given."""
    seen = []

    def spy(rows):
        seen.append(rows)
        return ScaledManhattan.fit(rows)

    resampled_fit(spy, seed=3)(ENROL)
    rows = seen[0]

    assert rows.shape == ENROL.shape
    assert all((ENROL == row).all(axis=1).any() for row in rows)
    assert len(np.unique(rows, axis=0)) < len(ENROL)  # some rows drawn twice


def aa_differences(values_by_pair):
    """Per-fold A/A differences: AUC values given per pair as (k=10 list, k=200 list)."""
    rows = []
    for pair, (k10, k200) in enumerate(values_by_pair):
        for fold, (a, b) in enumerate(zip(k10, k200, strict=True)):
            for k, value in ((10, a), (200, b)):
                rows.append((k, "auc", value, pair, fold // 2, fold % 2))
    return pd.DataFrame(rows, columns=["enroll_k", "metric", "estimate", "pair", "repeat", "half"])


def test_noise_floor_uses_the_ten_fold_mean_of_the_average_over_k():
    """Decision 002's headline number: mean over k within a fold, then mean over folds."""
    # pair 0: k=10 all +0.02, k=200 all 0.00 -> +0.01; pair 1: -0.01; pair 2: 0.
    diffs = aa_differences(
        [([0.02] * 10, [0.0] * 10), ([-0.02] * 10, [0.0] * 10), ([0.0] * 10, [0.0] * 10)]
    )

    floor = noise_floor(diffs).loc["auc"]

    assert floor["n_pairs"] == 3
    assert floor["sd_10fold_mean_diff"] == pytest.approx(0.01)
    assert floor["max_abs_10fold_mean_diff"] == pytest.approx(0.01)
    assert floor["threshold"] == pytest.approx(0.03)  # 3 x 0.01


def test_threshold_is_three_sd_rounded_up_to_a_thousandth():
    diffs = aa_differences([([0.0027] * 10, [0.0027] * 10), ([-0.0027] * 10, [-0.0027] * 10)])
    expected = np.ceil(3 * float(np.std([0.0027, -0.0027], ddof=1)) * 1000) / 1000

    assert noise_floor(diffs).loc["auc", "threshold"] == pytest.approx(expected)


def test_sign_counts_read_each_pair_in_both_directions():
    """A - B and B - A are equally valid A/A pairs, so 7 positive folds also means 3."""
    k10 = [0.01] * 7 + [-0.01] * 3
    diffs = aa_differences([(k10, [0.0] * 10)])

    floor = noise_floor(diffs).loc["auc"]

    assert floor["most_folds_same_sign"] == 7
    assert floor["share_reaching_8_of_10"] == 0.0
    diffs = aa_differences([([0.01] * 9 + [-0.01], [0.0] * 10)])
    assert noise_floor(diffs).loc["auc", "share_reaching_8_of_10"] == pytest.approx(0.5)
