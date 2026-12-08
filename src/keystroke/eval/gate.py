"""The sanity gate for pre-trained encoders (decision 007, control 1; details: decision 011).

On one external source's validation users: each user enrols with their first 10 windows; genuine
tests are their windows from units (sentences, sessions) that no enrolment window touches, so no
genuine test shares a text with the enrolment; impostors are 16 other gate users, drawn with a
fixed seed, each contributing its first 10 windows. Scores come from the Phase 2 primary scorer;
the metric is pooled AUC. CMU is never used here.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from keystroke.models.windows import Windows
from keystroke.verify.embedding import MeanEuclidean

ENROL = 10
N_IMPOSTORS = 16
GATE_SEED = 2028  # decision 011
AALTO_GATE_USERS = 500


@dataclass(frozen=True)
class Trial:
    """Window indices of one user's enrolment, genuine tests and impostor tests."""

    enrol: np.ndarray
    genuine: np.ndarray
    impostor: np.ndarray


def gate_users(windows: Windows, n: int, seed: int = GATE_SEED) -> list[str]:
    """Draw ``n`` users (sorted as strings before the seeded draw); return them sorted.

    Raises:
        ValueError: fewer than ``n`` users are available.

    """
    population = sorted(set(windows.subject))
    if n > len(population):
        raise ValueError(f"Asked for {n} users, only {len(population)} available.")
    order = np.random.default_rng(seed).permutation(len(population))[:n]
    return sorted(population[i] for i in order)


def gate_trials(
    windows: Windows, users: list[str], n_impostors: int = N_IMPOSTORS, seed: int = GATE_SEED
) -> dict[str, Trial]:
    """Build every eligible user's trial; users without a genuine test are left out."""
    rng = np.random.default_rng(seed)
    own = {u: np.flatnonzero(windows.subject == u) for u in sorted(users)}
    trials = {}
    for user, index in own.items():
        enrol = index[:ENROL]
        touched = set(windows.unit[enrol])
        genuine = index[ENROL:][~np.isin(windows.unit[index[ENROL:]], list(touched))]
        others = [u for u in own if u != user]
        chosen = rng.choice(len(others), size=n_impostors, replace=False)
        impostor = np.concatenate([own[others[i]][:ENROL] for i in sorted(chosen)])
        if len(enrol) == ENROL and len(genuine):
            trials[user] = Trial(enrol=enrol, genuine=genuine, impostor=impostor)
    return trials


def gate_auc(embeddings: np.ndarray, trials: dict[str, Trial]) -> float:
    """Pooled AUC of the primary scorer over every trial."""
    scores, labels = [], []
    for trial in trials.values():
        template = MeanEuclidean.fit(embeddings[trial.enrol])
        scores += [
            template.score(embeddings[trial.genuine]),
            template.score(embeddings[trial.impostor]),
        ]
        labels += [np.ones(len(trial.genuine)), np.zeros(len(trial.impostor))]
    return float(roc_auc_score(np.concatenate(labels), np.concatenate(scores)))
