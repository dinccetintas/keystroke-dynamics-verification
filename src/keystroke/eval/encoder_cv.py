"""One development fold for a learned encoder: train on the training half, score the other.

For a fold (decision 001) the encoder is trained on the CMU windows of the training half only,
with input statistics from those windows (decisions 007 and 008). The validation half is then
embedded and scored under the brief's protocol (``score_group``) by the primary scorer and the
diagnostic panel (decision 008, item 1): mean Euclidean (primary), cosine to the centroid,
and scaled Manhattan on the embedding; MAP@R on all validation attempts is scorer-free.

Leakage is refused, not just asserted: a validation subject among the training subjects, or a
training window from a validation subject, raises ``ValueError``.

Each attempt is embedded once: ``score_group`` hands verifiers raw 31-column rows, so embeddings
are cached by row content. The encoder is deterministic in evaluation mode, so a cached row has
exactly the embedding it would get again.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from evaluate import evaluate
from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.eval.cv import Fold
from keystroke.eval.retrieval import map_at_r
from keystroke.eval.scoring import Fit, score_group
from keystroke.models.e1 import E1, FILLS
from keystroke.models.sampler import PKSampler
from keystroke.models.tensors import TimingScaler, encoder_arrays, windows_from_cmu_rows
from keystroke.models.train import EncoderFactory, TrainConfig, embed, train_encoder
from keystroke.models.windows import Windows, cmu_windows
from keystroke.verify.baseline import ScaledManhattan
from keystroke.verify.embedding import CentroidCosine, MeanEuclidean, transformed_fit

PRIMARY = "mean_euclidean"
SCORERS: dict[str, Fit] = {
    PRIMARY: MeanEuclidean.fit,
    "centroid_cosine": CentroidCosine.fit,
    "scaled_manhattan": ScaledManhattan.fit,
}


@dataclass(frozen=True)
class FoldResult:
    """Scores and metrics of one fold for every scorer, MAP@R and the training losses."""

    scores: dict[str, pd.DataFrame]
    metrics: pd.DataFrame  # evaluate() rows with a "scorer" column
    map_at_r: float
    losses: list[float]


class _CachedEmbedding:
    """Map 31-column CMU rows to embeddings, computing each distinct row once."""

    def __init__(self, compute: Callable[[np.ndarray], np.ndarray]) -> None:
        self._compute = compute
        self._cache: dict[bytes, np.ndarray] = {}

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        keys = [row.tobytes() for row in rows]
        missing = [i for i, key in enumerate(keys) if key not in self._cache]
        if missing:
            for i, vector in zip(missing, self._compute(rows[missing]), strict=True):
                self._cache[keys[i]] = vector
        return np.stack([self._cache[key] for key in keys])


def training_rows(table: pd.DataFrame, fold: Fold) -> pd.DataFrame:
    """Return the CMU attempts of ``fold.train``, refusing any validation subject.

    Raises:
        ValueError: a validation subject would take part in training.

    """
    if set(fold.train) & set(fold.val):
        raise ValueError("A validation subject is in the training half.")
    rows = table[table["subject"].isin(fold.train)]
    if set(rows["subject"]) & set(fold.val):
        raise ValueError("A training attempt comes from a validation subject.")
    return rows


def fit_e1(table: pd.DataFrame, fold: Fold, fill: str = "mean") -> E1:
    """Fit E1 on the clean attempts of ``fold.train`` (decisions 015 and 017).

    Raises:
        ValueError: ``fill`` is unknown, or a validation subject would take part in fitting.

    """
    if fill not in FILLS:
        raise ValueError(f"Unknown fill {fill!r}; expected one of {FILLS}.")
    rows = training_rows(table, fold)
    return E1.fit(rows[TIMING_COLUMNS].to_numpy(), rows["subject"].to_numpy(), fill)


def training_windows(table: pd.DataFrame, fold: Fold) -> Windows:
    """Return the CMU windows of ``fold.train``, refusing any validation subject.

    Raises:
        ValueError: a validation subject would take part in training.

    """
    windows = cmu_windows(training_rows(table, fold))
    if set(windows.subject) & set(fold.val):
        raise ValueError("A training window comes from a validation subject.")
    return windows


def score_fold(
    table: pd.DataFrame,
    fold: Fold,
    transform: Callable[[np.ndarray], np.ndarray],
    test_table: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, float]:
    """Score ``fold.val`` with every scorer after ``transform``; return scores, metrics, MAP@R.

    ``transform`` maps raw 31-column CMU rows to embeddings and must already be fitted on the
    training half only. Each distinct row is embedded once. ``test_table`` (decision 017)
    supplies perturbed test attempts; enrolment and MAP@R use ``table``'s clean rows.
    """
    cached = _CachedEmbedding(transform)
    scores, metrics = {}, []
    for name, fit in SCORERS.items():
        scores[name], _ = score_group(
            table, fold.val, transformed_fit(fit, cached), test_table=test_table
        )
        metrics.append(evaluate(scores[name]).assign(scorer=name))
    val = table[table["subject"].isin(fold.val)]
    retrieval = map_at_r(cached(val[TIMING_COLUMNS].to_numpy()), val["subject"].to_numpy())
    return scores, pd.concat(metrics, ignore_index=True), retrieval


def run_fold(
    table: pd.DataFrame,
    fold: Fold,
    make_encoder: EncoderFactory,
    config: TrainConfig,
    scaler: TimingScaler | None = None,
) -> FoldResult:
    """Train on ``fold.train``, score ``fold.val`` with every scorer.

    ``scaler`` defaults to one fitted on the fold's training windows (A0). External arms pass
    the scaler their pre-training used (decision 011, choice 2).

    Raises:
        ValueError: a validation subject would take part in training.

    """
    windows = training_windows(table, fold)
    scaler = TimingScaler.fit(windows) if scaler is None else scaler
    arrays = encoder_arrays(windows, scaler)
    sampler = PKSampler(windows.subject, windows.unit, config.p, config.k, config.seed)
    encoder = make_encoder(config.seed)
    losses = train_encoder(encoder, arrays, sampler, config)

    scores, metrics, retrieval = score_fold(
        table,
        fold,
        lambda rows: embed(encoder, encoder_arrays(windows_from_cmu_rows(rows), scaler)),
    )
    return FoldResult(scores=scores, metrics=metrics, map_at_r=retrieval, losses=losses)
