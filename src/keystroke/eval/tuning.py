"""Decision 010's choice of a grid configuration on the inner split.

Each configuration (steps, learning rate) is run with the same seeds; the one with the highest
seed-mean of the primary metric is the best. Because 5 validation subjects separate
configurations poorly, a near tie goes to the cheaper configuration: the cheapest one whose mean
is within one seed standard deviation of the best (fewer steps first, then the higher learning
rate) is chosen.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, order=True)
class Config:
    """One grid point."""

    steps: int
    lr: float


def _cheapness(config: Config) -> tuple[int, float]:
    return config.steps, -config.lr


def choose(scores: dict[Config, list[float]]) -> Config:
    """Return the configuration decision 010 picks from per-seed scores.

    Raises:
        ValueError: configurations were run with different numbers of seeds.

    """
    if len({len(v) for v in scores.values()}) != 1:
        raise ValueError("Every configuration must be run with the same seeds.")
    means = {c: float(np.mean(v)) for c, v in scores.items()}
    best = max(means, key=means.get)
    margin = float(np.std(scores[best], ddof=1))
    for config in sorted(scores, key=_cheapness):
        if means[best] - means[config] < margin or config == best:
            return config
    return best
