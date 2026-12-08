"""Tests for the decision 002 rule applied to two arms' per-fold metrics."""

import pandas as pd
import pytest

from keystroke.eval.compare import THRESHOLD, compare_arms

POOLED = "pooled (one global threshold)"


def fold_metrics(auc_by_fold, eer=0.2, fnr=0.8):
    """Per-fold metric rows shaped like ``evaluate`` output tagged with repeat and half."""
    rows = []
    for i, auc in enumerate(auc_by_fold):
        for k in (10, 200):
            for view in (POOLED, "per-subject mean"):
                rows.append(
                    {
                        "enroll_k": k,
                        "view": view,
                        "auc": auc,
                        "fpr@tpr0.95": 0.5,
                        "fnr@tnr0.99": fnr,
                        "eer": eer,
                        "repeat": i // 2,
                        "half": i % 2,
                    }
                )
    return pd.DataFrame(rows)


REFERENCE = fold_metrics([0.85] * 10)


def test_large_consistent_gain_is_real():
    result = compare_arms(fold_metrics([0.862] * 10), REFERENCE)

    assert result.verdict == "real"
    assert result.mean_difference == pytest.approx(0.012)
    assert result.folds_positive == 10


def test_threshold_follows_the_200_pair_aa_rerun():
    """Decision 002, amendment 1: 3 x 0.0034 rounded up; the control row's +0.0096 falls short."""
    assert THRESHOLD == 0.011
    assert compare_arms(fold_metrics([0.8596] * 10), REFERENCE).verdict == "inconclusive"


def test_gain_below_threshold_is_inconclusive():
    assert compare_arms(fold_metrics([0.855] * 10), REFERENCE).verdict == "inconclusive"


def test_gain_in_only_seven_folds_is_inconclusive():
    aucs = [0.88] * 7 + [0.84] * 3

    result = compare_arms(fold_metrics(aucs), REFERENCE)

    assert result.mean_difference > THRESHOLD
    assert result.folds_positive == 7
    assert result.verdict == "inconclusive"


def test_guardrail_failure_rejects_a_real_gain():
    candidate = fold_metrics([0.862] * 10, eer=0.21)

    assert compare_arms(candidate, REFERENCE).verdict == "rejected by guardrail"


def test_threshold_can_be_raised_by_seed_noise():
    assert compare_arms(fold_metrics([0.86] * 10), REFERENCE, threshold=0.02).verdict == (
        "inconclusive"
    )


def test_per_k_differences_are_reported_separately():
    candidate = fold_metrics([0.86] * 10)
    candidate.loc[candidate.enroll_k == 200, "auc"] = 0.85

    result = compare_arms(candidate, REFERENCE)

    assert result.per_k[10] == pytest.approx(0.01)
    assert result.per_k[200] == pytest.approx(0.0)
    assert result.mean_difference == pytest.approx(0.005)


def test_arms_must_cover_the_same_folds():
    with pytest.raises(ValueError):
        compare_arms(fold_metrics([0.86] * 9), REFERENCE)
