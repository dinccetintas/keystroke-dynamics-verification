"""Tests for the encoder training loop and the encoder dev-CV pipeline (plan step D3).

A toy encoder keeps the tests fast; the pipeline does not depend on the encoder's form.
"""

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from keystroke.data.cmu import TIMING_COLUMNS, load_cmu
from keystroke.data.download import CMU_PATH
from keystroke.eval.cv import SPLITS_PATH, Fold, folds, load_halves
from keystroke.eval.encoder_cv import SCORERS, _CachedEmbedding, run_fold, score_fold, training_rows
from keystroke.eval.protocol import TEST_SESSIONS
from keystroke.models.sampler import PKSampler
from keystroke.models.tensors import N_FEATURES, EncoderArrays, TimingScaler, encoder_arrays
from keystroke.models.train import TrainConfig, embed, train_encoder
from keystroke.models.windows import KEY_VOCAB, cmu_windows

needs_cmu = pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")


class ToyEncoder(nn.Module):
    """Mean over positions of a linear map of the five features and a key embedding."""

    def __init__(self, seed: int, d: int = 8) -> None:
        """Initialise the weights from ``seed``."""
        super().__init__()
        torch.manual_seed(seed)
        self.key = nn.Embedding(len(KEY_VOCAB), 4)
        self.linear = nn.Linear(N_FEATURES + 4 + 1, d)

    def forward(self, features: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Embed ``(n, 10, 5)`` features and ``(n, 10)`` keys into ``(n, d)``."""
        position = torch.linspace(0, 1, features.shape[1]).expand(features.shape[0], -1)
        x = torch.cat([features, self.key(key), position.unsqueeze(-1)], dim=-1)
        return self.linear(x).mean(dim=1)


CONFIG = TrainConfig(steps=30, lr=1e-2, p=12, k=4, seed=0)


@pytest.fixture(scope="module")
def table():
    return load_cmu()


@pytest.fixture(scope="module")
def fold(table):
    return folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))[0]


@needs_cmu
def test_a_validation_subject_in_training_is_refused(table, fold):
    leaky = Fold(repeat=0, half=0, train=[*fold.train, fold.val[0]], val=fold.val)

    with pytest.raises(ValueError, match="validation"):
        run_fold(table, leaky, ToyEncoder, CONFIG)
    with pytest.raises(ValueError, match="validation"):
        training_rows(table, leaky)


@needs_cmu
def test_same_seed_gives_the_same_scores(table, fold):
    first = run_fold(table, fold, ToyEncoder, CONFIG)
    second = run_fold(table, fold, ToyEncoder, CONFIG)

    for name in SCORERS:
        np.testing.assert_array_equal(first.scores[name]["score"], second.scores[name]["score"])
    assert first.map_at_r == second.map_at_r
    assert first.losses == second.losses


@needs_cmu
def test_every_scorer_scores_the_full_protocol(table, fold):
    result = run_fold(table, fold, ToyEncoder, CONFIG)

    assert set(result.scores) == set(SCORERS)
    for scores in result.scores.values():
        assert set(scores["subject"]) == set(fold.val)
        assert len(scores) == 17 * 840 * 2
    assert set(result.metrics["view"]) >= {"pooled (one global threshold)"}
    assert 0 <= result.map_at_r <= 1


@needs_cmu
def test_shuffled_validation_identities_give_chance_auc(table, fold):
    """Canary: if who-typed-what is shuffled among validation rows, nothing can beat chance.

    Impostor rows are reps 1-10 of each session (brief's protocol), genuine rows reps 1-50; with
    identities destroyed, that position difference alone moves AUC to about 0.44 (measured,
    decision 001 note). Chance is therefore checked on genuine rows of reps 1-10 only.
    """
    shuffled = table.copy()
    val = shuffled["subject"].isin(fold.val)
    rng = np.random.default_rng(0)
    shuffled.loc[val, "subject"] = rng.permutation(shuffled.loc[val, "subject"].to_numpy())

    result = run_fold(shuffled, fold, ToyEncoder, CONFIG)

    for scores in result.scores.values():
        for _, group in scores.groupby("enroll_k"):
            same_position = group[(group["label"] == 0) | (group["rep"] <= 10)]
            auc = roc_auc_score(same_position["label"], same_position["score"])
            assert 0.45 < auc < 0.55


@needs_cmu
def test_training_lowers_the_loss(table, fold):
    windows = cmu_windows(table[table["subject"].isin(fold.train)])
    arrays = encoder_arrays(windows, TimingScaler.fit(windows))
    config = TrainConfig(steps=300, lr=1e-2, p=12, k=4, seed=0)
    sampler = PKSampler(windows.subject, windows.unit, config.p, config.k, config.seed)

    losses = train_encoder(ToyEncoder(0), arrays, sampler, config)

    # chance is ln 12 = 2.48; a batch mean over 50 steps has a standard error of about 0.015
    assert np.mean(losses[-50:]) < np.mean(losses[:50]) - 0.05


def test_embed_returns_one_row_per_window_without_training_noise():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(5, 10, N_FEATURES)).astype(np.float32)
    key = rng.integers(0, len(KEY_VOCAB), size=(5, 10))
    encoder = ToyEncoder(0)
    arrays = EncoderArrays(features=features, key=key)
    a, b = embed(encoder, arrays), embed(encoder, arrays)

    assert a.shape == (5, 8)
    np.testing.assert_array_equal(a, b)


def test_cached_embedding_computes_each_row_once_and_keeps_changed_rows_apart():
    calls = []

    def compute(rows):
        calls.append(len(rows))
        return rows[:, :2] * 10

    cached = _CachedEmbedding(compute)
    x = np.arange(12.0).reshape(4, 3)
    first = cached(x)
    nudged = x[1:2].copy()
    nudged[0, 0] += 1e-9
    gone = x[2:3].copy()
    gone[0, 1] = np.nan
    second = cached(np.vstack([x, nudged, gone]))

    assert calls == [4, 2]  # only the two changed rows are computed again
    np.testing.assert_array_equal(second[:4], first)
    assert second[4, 0] != first[1, 0]
    assert np.isnan(second[5, 1])


def _first_five(rows):
    return np.nan_to_num(rows[:, :5])


@needs_cmu
def test_score_fold_perturbs_test_attempts_only(table, fold):
    columns = list(TIMING_COLUMNS)[:5]
    clean, _, _ = score_fold(table, fold, _first_five)

    enrolment_changed = table.copy()
    rows = enrolment_changed["sessionIndex"].between(1, 4)
    enrolment_changed.loc[rows, columns] += 1.0
    same, _, _ = score_fold(table, fold, _first_five, test_table=enrolment_changed)

    test_changed = table.copy()
    rows = test_changed["sessionIndex"].isin(TEST_SESSIONS)
    test_changed.loc[rows, columns] += 0.05
    moved, _, _ = score_fold(table, fold, _first_five, test_table=test_changed)

    for name in SCORERS:
        np.testing.assert_array_equal(same[name]["score"], clean[name]["score"])
        assert not np.allclose(moved[name]["score"], clean[name]["score"])
