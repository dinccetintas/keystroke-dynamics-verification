"""A/A arm for measuring the noise floor: same detector, resampled enrolment rows.

Two arms built with ``resampled_fit`` under different seeds are equally good in
expectation, so any difference between them is chance. Comparing one resampled arm with
the plain detector would not be a fair A/A: a template from rows drawn with replacement
holds only about 63% distinct attempts, so it is slightly worse on purpose.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from keystroke.eval.scoring import Fit, Template


def resampled_fit(fit: Fit, seed: int) -> Callable[[np.ndarray], Template]:
    """Wrap ``fit`` so each call fits on its enrolment rows drawn with replacement.

    The wrapper keeps one generator, so a fixed seed and a fixed calling order (as in
    ``score_group``) reproduce the same templates.
    """
    rng = np.random.default_rng(seed)

    def fit_resampled(enrolment: np.ndarray) -> Template:
        return fit(enrolment[rng.integers(0, len(enrolment), len(enrolment))])

    return fit_resampled


def _round_up(value: float, step: float = 0.001) -> float:
    return float(np.ceil(round(value / step, 9)) * step)


def noise_floor(diffs: pd.DataFrame, min_folds: int = 8) -> pd.DataFrame:
    """Decision 002's noise floor from per-fold A/A differences, one row per metric.

    ``diffs`` holds one row per pair, fold (``repeat``, ``half``), ``enroll_k`` and metric with
    the difference in ``estimate``. As in every comparison, a fold's value is the mean over
    ``enroll_k`` and a pair's value is the mean over its folds. Returned per metric:

    - ``sd_10fold_mean_diff`` and ``max_abs_10fold_mean_diff`` across pairs;
    - ``threshold``: three times that sd, rounded up to 0.001 (decision 002, rule 2);
    - ``most_folds_same_sign`` and ``share_reaching_<min_folds>_of_10``: each pair read in both
      directions, because A - B and B - A are equally valid A/A comparisons.
    """
    per_fold = diffs.groupby(["metric", "pair", "repeat", "half"])["estimate"].mean()
    per_pair = per_fold.groupby(["metric", "pair"]).mean()
    positive = (per_fold > 0).groupby(["metric", "pair"]).sum()
    negative = (per_fold < 0).groupby(["metric", "pair"]).sum()
    directed = pd.concat([positive, negative])
    by_metric = per_pair.groupby("metric")
    sd = by_metric.std()
    return pd.DataFrame(
        {
            "n_pairs": by_metric.size(),
            "sd_10fold_mean_diff": sd,
            "max_abs_10fold_mean_diff": per_pair.abs().groupby("metric").max(),
            "threshold": sd.map(lambda v: _round_up(3 * v)),
            "most_folds_same_sign": directed.groupby("metric").max(),
            f"share_reaching_{min_folds}_of_10": (directed >= min_folds).groupby("metric").mean(),
        }
    )
