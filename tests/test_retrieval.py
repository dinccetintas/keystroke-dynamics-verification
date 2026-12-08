"""Tests for MAP@R (Musgrave et al., arXiv 2003.08505, §3.2, Eq. 3-4 and Table 3)."""

import numpy as np
import pytest

from keystroke.eval.retrieval import average_precision_at_r, map_at_r


@pytest.mark.parametrize(
    ("correct", "expected"),
    [
        ([1] + [0] * 9, 0.10),  # Table 3, R = 10: only the 1st correct
        ([1] + [0] * 8 + [1], 0.12),  # 1st and 10th correct
        ([1, 1] + [0] * 8, 0.20),  # 1st and 2nd correct
        ([1] * 10, 1.00),  # all correct
    ],
)
def test_worked_examples_from_the_paper(correct, expected):
    assert average_precision_at_r(np.array(correct, dtype=bool)) == pytest.approx(expected)


def test_perfect_clusters_score_one():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 8)) * 10
    emb = np.repeat(centres, 5, axis=0) + rng.normal(size=(15, 8)) * 0.01
    labels = np.repeat(["a", "b", "c"], 5)

    assert map_at_r(emb, labels) == pytest.approx(1.0)


def test_the_query_is_not_its_own_reference():
    """Two identical points per label: without excluding the query, R would count itself."""
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = np.array(["a", "a", "b", "b"])

    assert map_at_r(emb, labels) == pytest.approx(1.0)


def test_ranking_uses_direction_only():
    """Embeddings are L2-normalised first, as for every Phase 2 scorer."""
    emb = np.array([[1.0, 0.0], [5.0, 0.1], [0.0, 1.0], [0.1, 7.0]])
    labels = np.array(["a", "a", "b", "b"])

    assert map_at_r(emb, labels) == pytest.approx(1.0)


def test_random_embeddings_score_near_chance():
    rng = np.random.default_rng(1)
    labels = np.repeat(np.arange(10), 30)

    value = map_at_r(rng.normal(size=(300, 16)), labels)

    assert value < 0.2  # chance precision is about 29 / 299
