"""Smoke tests for the brief's reference scorer.

evaluate.py is copied byte-for-byte from the brief and is what the assessors run.
These tests do not change it; they pin down how it behaves on inputs whose
correct answer is known, so later code can rely on its conventions
(higher score = more likely genuine, three views per enrolment size).
"""

import numpy as np
import pandas as pd

from evaluate import evaluate, operating_points


def test_perfectly_separated_scores_give_zero_error():
    """Every genuine score above every impostor score: AUC is 1, all error rates are 0."""
    labels = np.array([1] * 20 + [0] * 80)
    scores = np.concatenate([np.linspace(1.0, 2.0, 20), np.linspace(-2.0, -1.0, 80)])

    metrics = operating_points(labels, scores)

    assert metrics["auc"] == 1.0
    assert metrics["fpr@tpr0.95"] == 0.0
    assert metrics["fnr@tnr0.99"] == 0.0
    assert metrics["eer"] == 0.0


def test_inverted_scores_are_scored_as_worse_than_chance():
    """Flipping the sign must hurt: the scorer assumes higher means more genuine."""
    labels = np.array([1] * 20 + [0] * 80)
    scores = np.concatenate([np.linspace(1.0, 2.0, 20), np.linspace(-2.0, -1.0, 80)])

    metrics = operating_points(labels, -scores)

    assert metrics["auc"] == 0.0
    assert metrics["fpr@tpr0.95"] == 1.0


def test_evaluate_reports_three_views_per_enrolment_size():
    """One pooled row, one per-subject mean row and one per-subject worst row per enroll_k."""
    rng = np.random.default_rng(0)
    rows = []
    for enroll_k in (10, 200):
        for subject in ("s004", "s008"):
            for label, centre, count in ((1, 1.0, 30), (0, -1.0, 90)):
                for score in rng.normal(centre, 1.0, count):
                    rows.append(
                        {"subject": subject, "enroll_k": enroll_k, "label": label, "score": score}
                    )

    table = evaluate(pd.DataFrame(rows))

    assert len(table) == 6
    assert set(table["enroll_k"]) == {10, 200}
    assert table["view"].nunique() == 3
    worst = table[table["view"] == "per-subject worst"]
    mean = table[table["view"] == "per-subject mean"]
    # "Worst" is the lowest AUC and the highest error rate across subjects.
    assert (worst["auc"].values <= mean["auc"].values).all()
    assert (worst["eer"].values >= mean["eer"].values).all()
