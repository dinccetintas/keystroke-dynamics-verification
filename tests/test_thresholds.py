"""Tests for the threshold policy (plan Phase 3, step 6): dev-chosen thresholds, realised rates."""

import numpy as np
import pandas as pd

from evaluate import operating_points
from keystroke.eval.thresholds import operating_thresholds, realised_rates

RNG = np.random.default_rng(3)


def test_thresholds_reproduce_the_scorers_operating_points():
    y = np.r_[np.ones(200), np.zeros(640)]
    s = np.r_[RNG.normal(1.5, 1, 200), RNG.normal(0, 1, 640)]
    t = operating_thresholds(y, s)
    reference = operating_points(y, s)

    fpr_at = (s[y == 0] >= t["tpr0.95"]).mean()
    tpr_at = (s[y == 1] >= t["tpr0.95"]).mean()
    assert tpr_at >= 0.95
    assert fpr_at == reference["fpr@tpr0.95"]

    fnr_at = 1 - (s[y == 1] >= t["tnr0.99"]).mean()
    tnr_at = 1 - (s[y == 0] >= t["tnr0.99"]).mean()
    assert tnr_at >= 0.99
    assert np.isclose(fnr_at, reference["fnr@tnr0.99"])


def test_known_answer_on_a_tiny_example():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s = np.array([4.0, 3.0, 2.0, 1.0, 2.5, 0.5, 0.2, 0.1])
    t = operating_thresholds(y, s, tpr_target=0.75, tnr_target=0.75)
    # roc_curve drops collinear points, as the scorer does: at FPR 1/4 the threshold that also
    # accepts the fourth genuine attempt (1.0, TPR 4/4) replaces 2.0 (TPR 3/4).
    assert t["tpr0.75"] == 1.0
    assert t["tnr0.75"] == 1.0  # highest TPR with FPR <= 1/4


def test_realised_rates_apply_a_fixed_threshold_per_k():
    scores = pd.DataFrame(
        {
            "enroll_k": [10] * 4 + [200] * 4,
            "label": [1, 1, 0, 0] * 2,
            "score": [3.0, 1.0, 2.0, 0.0, 3.0, 2.5, 1.0, 0.0],
        }
    )
    out = realised_rates(scores, {10: {"tpr0.95": 1.5}, 200: {"tpr0.95": 2.0}})
    row10 = out[(out["enroll_k"] == 10)].iloc[0]
    assert (row10["tpr"], row10["fpr"]) == (0.5, 0.5)
    row200 = out[(out["enroll_k"] == 200)].iloc[0]
    assert (row200["tpr"], row200["fpr"]) == (1.0, 0.0)
