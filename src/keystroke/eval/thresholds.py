"""Thresholds chosen on development data and the rates they give elsewhere (plan Phase 3, step 6).

The brief's scorer picks each operating point's threshold on the very scores it reports, which
production cannot do: there the threshold is fixed in advance. ``operating_thresholds`` returns
the thresholds behind the scorer's two operating points, with its convention (``roc_curve``;
accept a score at or above the threshold): the first threshold reaching TPR >= 95%, and the one
with the highest TPR keeping FPR <= 1%. ``realised_rates`` applies fixed thresholds to another
score file and reports the TPR and FPR they actually give.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

TPR_TARGET = 0.95
TNR_TARGET = 0.99


def operating_thresholds(
    y: np.ndarray, s: np.ndarray, tpr_target: float = TPR_TARGET, tnr_target: float = TNR_TARGET
) -> dict[str, float]:
    """Return the thresholds of the TPR and TNR operating points, keyed ``tpr0.95``, ``tnr0.99``."""
    fpr, tpr, thresholds = roc_curve(y, s)
    at_tpr = thresholds[np.argmax(tpr >= tpr_target)]
    allowed = np.flatnonzero(fpr <= 1 - tnr_target)
    at_tnr = thresholds[allowed[np.argmax(tpr[allowed])]]
    return {f"tpr{tpr_target:g}": float(at_tpr), f"tnr{tnr_target:g}": float(at_tnr)}


def realised_rates(
    scores: pd.DataFrame, thresholds: Mapping[int, Mapping[str, float]]
) -> pd.DataFrame:
    """Pooled TPR and FPR of each fixed threshold, per enrolment size."""
    rows = []
    for k, by_target in thresholds.items():
        group = scores[scores["enroll_k"] == k]
        genuine = group.loc[group["label"] == 1, "score"].to_numpy()
        impostor = group.loc[group["label"] == 0, "score"].to_numpy()
        for target, t in by_target.items():
            rows.append(
                {
                    "enroll_k": k,
                    "target": target,
                    "threshold": t,
                    "tpr": float((genuine >= t).mean()),
                    "fpr": float((impostor >= t).mean()),
                }
            )
    return pd.DataFrame(rows)
