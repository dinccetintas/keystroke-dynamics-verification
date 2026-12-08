"""Tests for the subject-block bootstrap of pooled metrics (single file and paired)."""

import numpy as np
import pandas as pd
import pytest

from evaluate import evaluate
from keystroke.eval.bootstrap import (
    METRICS,
    block_index,
    bootstrap_ci,
    draw_subjects,
    paired_difference_ci,
    replicate_index,
)
from keystroke.eval.scoring import SCORE_COLUMNS

SUBJECTS = [f"s{i:03d}" for i in range(2, 19)]


def noisy_scores(seed=0, subjects=SUBJECTS):
    """840 rows per subject and k; genuine scores higher on average, with overlap."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in (10, 200):
        for subject in subjects:
            offset = rng.normal(0, 1)  # subjects differ in score scale, as templates do
            for label, count, centre in ((1, 200, 1.5), (0, 640, 0.0)):
                for j, value in enumerate(rng.normal(centre + offset, 1.0, count)):
                    rows.append((subject, k, "x", 5, j, label, value))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


SCORES = noisy_scores()


def test_draws_are_seeded_and_use_only_known_subjects():
    draws = draw_subjects(SUBJECTS, n_boot=50, seed=3)

    assert draws.shape == (50, 17)
    assert set(draws.ravel()) <= set(SUBJECTS)
    np.testing.assert_array_equal(draws, draw_subjects(SUBJECTS, n_boot=50, seed=3))
    assert not np.array_equal(draws, draw_subjects(SUBJECTS, n_boot=50, seed=4))


def test_a_replicate_has_840_rows_per_drawn_subject_with_repeats_kept():
    one_k = SCORES[SCORES["enroll_k"] == 200].reset_index(drop=True)
    blocks = block_index(one_k)

    index = replicate_index(blocks, np.array(["s002", "s002", "s003"]))

    assert len(index) == 3 * 840
    drawn = one_k.loc[index, "subject"].value_counts()
    assert drawn.to_dict() == {"s002": 1680, "s003": 840}


def test_point_estimates_equal_the_reference_scorer():
    result = bootstrap_ci(SCORES, n_boot=20, seed=0)
    pooled = evaluate(SCORES)
    pooled = pooled[pooled["view"].str.startswith("pooled")].set_index("enroll_k")

    for _, row in result.iterrows():
        assert row["estimate"] == pooled.loc[row["enroll_k"], row["metric"]]


def test_result_has_one_row_per_enrolment_size_and_metric():
    result = bootstrap_ci(SCORES, n_boot=20, seed=0)

    assert list(result.columns) == ["enroll_k", "metric", "estimate", "low", "high"]
    assert len(result) == 2 * len(METRICS)


def test_interval_brackets_the_estimate_and_has_width():
    result = bootstrap_ci(SCORES, n_boot=200, seed=0)
    auc = result[result["metric"] == "auc"]

    assert (auc["low"] < auc["estimate"]).all()
    assert (auc["estimate"] < auc["high"]).all()


def test_same_seed_gives_the_same_interval():
    pd.testing.assert_frame_equal(
        bootstrap_ci(SCORES, n_boot=30, seed=7), bootstrap_ci(SCORES, n_boot=30, seed=7)
    )


def test_identical_files_differ_by_exactly_zero():
    result = paired_difference_ci(SCORES, SCORES.copy(), n_boot=50, seed=0)

    assert (result[["estimate", "low", "high"]] == 0).all().all()


def test_a_better_file_shows_a_positive_auc_difference():
    better = SCORES.copy()
    better.loc[better["label"] == 1, "score"] += 1.0

    result = paired_difference_ci(SCORES, better, n_boot=200, seed=0)
    auc = result[result["metric"] == "auc"]

    assert (auc["low"] > 0).all()


def test_paired_files_must_hold_the_same_attempts():
    shuffled = SCORES.copy()
    shuffled["rep"] = shuffled["rep"] + 1

    with pytest.raises(ValueError):
        paired_difference_ci(SCORES, shuffled, n_boot=10, seed=0)


def test_rows_from_several_folds_are_refused():
    """Decision 001: pooled metrics are computed within one half, never across halves."""
    two_folds = pd.concat([SCORES, SCORES], ignore_index=True)

    with pytest.raises(ValueError):
        bootstrap_ci(two_folds, n_boot=5, seed=0)


def test_two_halves_of_a_repeat_joined_are_refused():
    other_half = noisy_scores(seed=1, subjects=[f"s{i:03d}" for i in range(30, 47)])
    joined = pd.concat([SCORES, other_half], ignore_index=True)

    with pytest.raises(ValueError):
        bootstrap_ci(joined, n_boot=5, seed=0)


def test_incomplete_subject_is_refused():
    with pytest.raises(ValueError):
        bootstrap_ci(SCORES.drop(index=[0, 1]), n_boot=5, seed=0)


def test_zero_replicates_give_the_point_difference_without_an_interval():
    """``n_boot=0`` is the cheap path for the A/A noise floor: same estimate, no interval."""
    better = SCORES.copy()
    better.loc[better["label"] == 1, "score"] += 0.3

    point = paired_difference_ci(SCORES, better, n_boot=0)
    full = paired_difference_ci(SCORES, better, n_boot=20, seed=0)

    pd.testing.assert_series_equal(point["estimate"], full["estimate"])
    assert point[["low", "high"]].isna().all().all()
