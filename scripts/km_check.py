"""Reproduce Killourhy & Maxion (2009) on the development subjects (predictions P1, P2).

Their protocol (``keystroke.eval.km``), their four detectors, per-subject EER, then mean and
standard deviation over the 34 development subjects; impostors are the other 33. EER is
reported both ways: interpolated as in the authors' R script (what P1 is judged on) and the
nearest ROC point as in the brief's scorer. Results go to ``outputs/dev/km_check.csv``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root

from evaluate import operating_points  # noqa: E402
from keystroke.data.cmu import KEYS, TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.km import interpolated_eer, km_rows  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402
from keystroke.verify.classic import Euclidean, Mahalanobis, Manhattan  # noqa: E402

DETECTORS = {
    "scaled Manhattan": ScaledManhattan,
    "Mahalanobis": Mahalanobis,
    "Manhattan": Manhattan,
    "Euclidean": Euclidean,
}
PUBLISHED = {  # CMU benchmark page, 51 subjects: mean (sd)
    "scaled Manhattan": (0.0962, 0.0694),
    "Mahalanobis": (0.1101, 0.0645),
    "Manhattan": (0.1529, 0.0925),
    "Euclidean": (0.1706, 0.0952),
}
P1_BAND = (0.06, 0.13)
OUT = Path("outputs") / "dev" / "km_check.csv"


def main() -> None:
    """Score every development subject with every detector and compare with publication."""
    table = load_cmu()
    rows = []
    for subject in sorted(table["subject"].unique()):
        train, user, impostor = (r[TIMING_COLUMNS].to_numpy() for r in km_rows(table, subject))
        for name, detector in DETECTORS.items():
            template = detector.fit(train)
            user_scores, impostor_scores = template.score(user), template.score(impostor)
            labels = np.r_[np.ones(len(user)), np.zeros(len(impostor))]
            rows.append(
                {
                    "subject": subject,
                    "detector": name,
                    # The R script works on anomaly scores: negate ours.
                    "eer_interpolated": interpolated_eer(-user_scores, -impostor_scores),
                    "eer_nearest": operating_points(labels, np.r_[user_scores, impostor_scores])[
                        "eer"
                    ],
                }
            )
    result = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)

    summary = result.groupby("detector", sort=False)[["eer_interpolated", "eer_nearest"]].agg(
        ["mean", "std"]
    )
    summary[("published", "mean")] = [PUBLISHED[d][0] for d in summary.index]
    summary[("published", "std")] = [PUBLISHED[d][1] for d in summary.index]
    print(f"{table['subject'].nunique()} development subjects, impostors = the other 33\n")
    print(summary.round(4).to_string())

    sm = summary.loc["scaled Manhattan", ("eer_interpolated", "mean")]
    print(
        f"\nP1: scaled Manhattan interpolated EER {sm:.4f}, band {P1_BAND}: "
        f"{'HOLDS' if P1_BAND[0] <= sm <= P1_BAND[1] else 'FAILS'}"
    )
    ours = list(summary[("eer_interpolated", "mean")].sort_values().index)
    print(
        f"P2: ranking {ours}; published {list(PUBLISHED)}: "
        f"{'SAME' if ours == list(PUBLISHED) else 'DIFFERENT'}"
    )

    # Exact linear dependence in the features (why Mahalanobis needs a pseudo-inverse).
    pairs = list(zip(KEYS, KEYS[1:], strict=False))
    worst = max(
        (table[f"DD.{a}.{b}"] - table[f"H.{a}"] - table[f"UD.{a}.{b}"]).abs().max()
        for a, b in pairs
    )
    print(f"\nmax |DD - H - UD| over {len(pairs)} key pairs: {worst:.2e} s")


if __name__ == "__main__":
    main()
