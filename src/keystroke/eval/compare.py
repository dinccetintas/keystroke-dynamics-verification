"""Decision 002 rule: decide whether one arm is really better than another on dev-CV.

Inputs are per-fold metric tables (``evaluate`` output with ``repeat`` and ``half`` columns),
one per arm, covering the same 10 folds. The primary metric is pooled AUC averaged over
``enroll_k``; a difference is real only if its 10-fold mean exceeds the threshold, it is
positive in at least 8 folds, and neither guardrail (EER, FNR@TNR99, pooled, mean over k)
worsens by more than its limit. The threshold is three times the A/A spread (decision 002,
amendment 1: 200 pairs, sd 0.0034); decision 007 may raise it for seed noise.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

POOLED = "pooled (one global threshold)"
PRIMARY = "auc"
THRESHOLD = 0.011
MIN_FOLDS_POSITIVE = 8
# Guardrails: a higher value is worse for both; the limit is the largest allowed worsening.
GUARDRAILS = {"eer": 0.005, "fnr@tnr0.99": 0.02}
FOLD = ["repeat", "half"]


@dataclass(frozen=True)
class Comparison:
    """Candidate minus reference on the primary metric, with the verdict."""

    mean_difference: float
    folds_positive: int
    n_folds: int
    per_k: dict[int, float]
    guardrail_worsening: dict[str, float]
    verdict: str  # "real", "inconclusive" or "rejected by guardrail"


def _pooled(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    return fold_metrics[fold_metrics["view"] == POOLED]


def compare_arms(
    candidate: pd.DataFrame, reference: pd.DataFrame, threshold: float = THRESHOLD
) -> Comparison:
    """Apply the decision 002 rule to ``candidate - reference``.

    Raises:
        ValueError: the arms do not cover the same folds and enrolment sizes.

    """
    cand = _pooled(candidate).set_index([*FOLD, "enroll_k"]).sort_index()
    ref = _pooled(reference).set_index([*FOLD, "enroll_k"]).sort_index()
    if not cand.index.equals(ref.index):
        raise ValueError("Both arms must cover the same folds and enrolment sizes.")

    metrics = [PRIMARY, *GUARDRAILS]
    diff = cand[metrics] - ref[metrics]
    per_fold = diff.groupby(level=FOLD).mean()  # mean over enroll_k within each fold
    mean_difference = float(per_fold[PRIMARY].mean())
    folds_positive = int((per_fold[PRIMARY] > 0).sum())
    worsening = {m: float(per_fold[m].mean()) for m in GUARDRAILS}

    if mean_difference > threshold and folds_positive >= MIN_FOLDS_POSITIVE:
        guard_ok = all(worsening[m] <= limit for m, limit in GUARDRAILS.items())
        verdict = "real" if guard_ok else "rejected by guardrail"
    else:
        verdict = "inconclusive"
    per_k = diff[PRIMARY].groupby(level="enroll_k").mean()
    return Comparison(
        mean_difference=mean_difference,
        folds_positive=folds_positive,
        n_folds=len(per_fold),
        per_k={int(k): float(v) for k, v in per_k.items()},
        guardrail_worsening=worsening,
        verdict=verdict,
    )


@dataclass(frozen=True)
class SeededComparison:
    """Decision 007's seed rules: seed-averaged difference, fold signs and every seed pairing."""

    mean_difference: float
    folds_positive: int
    seeds_positive: int
    n_seeds: int
    threshold: float
    per_k: dict[int, float]
    guardrail_worsening: dict[str, float]
    verdict: str


def _fold_means(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Per fold, the pooled primary metric and guardrails averaged over ``enroll_k``."""
    pooled = _pooled(fold_metrics).set_index([*FOLD, "enroll_k"]).sort_index()
    return pooled[[PRIMARY, *GUARDRAILS]].groupby(level=FOLD).mean()


def seed_sd(runs: dict[int, pd.DataFrame]) -> float:
    """Return the standard deviation across seeds of the 10-fold mean primary metric.

    Raises:
        ValueError: fewer than two seeds, so no spread can be measured (it would be NaN and
            silently drop the seed term from ``max(THRESHOLD, 3 * sd)``).

    """
    if len(runs) < 2:
        raise ValueError("seed_sd needs at least two seeds.")
    return float(np.std([_fold_means(r)[PRIMARY].mean() for r in runs.values()], ddof=1))


def compare_seeded(
    candidate: dict[int, pd.DataFrame], reference: dict[int, pd.DataFrame], sd_seed: float
) -> SeededComparison:
    """Apply decision 002 with decision 007's seed rules to ``candidate - reference``.

    The seed-averaged difference is, per fold, the candidate's mean over its seeds minus the
    reference's mean over its seeds; with equal seed sets this is the mean of the paired
    differences. Seeds are paired by index, on the seeds both arms share (decision 012, item 4).
    Real only if the seed-averaged 10-fold mean difference exceeds ``max(THRESHOLD,
    3 * sd_seed)``, the seed-averaged per-fold difference is positive in at least 8 folds, every
    shared seed pairing's 10-fold mean difference is positive, and no guardrail worsens beyond
    its limit.

    Raises:
        ValueError: the arms share no seed, or some run does not cover the same folds and
            enrolment sizes as the others.

    """
    shared = sorted(set(candidate) & set(reference))
    if not shared:
        raise ValueError("The arms share no seed to pair.")
    cells = [
        _pooled(r).set_index([*FOLD, "enroll_k"]).index.sort_values()
        for r in (*candidate.values(), *reference.values())
    ]
    if any(not c.equals(cells[0]) for c in cells[1:]):
        raise ValueError("Every run must cover the same folds and enrolment sizes.")
    cand = {s: _fold_means(f) for s, f in candidate.items()}
    ref = {s: _fold_means(f) for s, f in reference.items()}
    averaged = sum(cand.values()) / len(cand) - sum(ref.values()) / len(ref)
    mean_difference = float(averaged[PRIMARY].mean())
    folds_positive = int((averaged[PRIMARY] > 0).sum())
    seeds_positive = sum(float((cand[s] - ref[s])[PRIMARY].mean()) > 0 for s in shared)
    worsening = {m: float(averaged[m].mean()) for m in GUARDRAILS}
    threshold = max(THRESHOLD, 3 * sd_seed)

    if (
        mean_difference > threshold
        and folds_positive >= MIN_FOLDS_POSITIVE
        and seeds_positive == len(shared)
    ):
        guard_ok = all(worsening[m] <= limit for m, limit in GUARDRAILS.items())
        verdict = "real" if guard_ok else "rejected by guardrail"
    else:
        verdict = "inconclusive"
    return SeededComparison(
        mean_difference=mean_difference,
        folds_positive=folds_positive,
        seeds_positive=seeds_positive,
        n_seeds=len(shared),
        threshold=threshold,
        per_k={k: _arm_mean_at_k(candidate, k) - _arm_mean_at_k(reference, k) for k in (10, 200)},
        guardrail_worsening=worsening,
        verdict=verdict,
    )


def _arm_mean_at_k(runs: dict[int, pd.DataFrame], k: int) -> float:
    """Pooled primary metric at enrolment size ``k``, averaged over folds and seeds."""
    return float(
        np.mean([_pooled(r).set_index("enroll_k")[PRIMARY].xs(k).mean() for r in runs.values()])
    )
