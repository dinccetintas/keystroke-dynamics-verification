"""Threshold policy for the freeze record (plan Phase 3, step 6): median of per-fold thresholds.

Reads the final verifier's saved development-CV scores (``outputs/p3/scores/<final>/``, final arm
from ``outputs/p3/choice.json``). Per fold and enrolment size, the thresholds of the brief's two
operating points are taken on that fold's pooled validation scores (``operating_thresholds``);
the frozen threshold is the median over the 10 folds. Also reported: what the median thresholds
realise on each fold (the spread a reader should expect on unseen people). Writes
``configs/thresholds.json``, which the freeze record commits. Development subjects only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verifier_ladder import OUT  # noqa: E402

from keystroke.eval.protocol import ENROLL_KS  # noqa: E402
from keystroke.eval.thresholds import operating_thresholds, realised_rates  # noqa: E402
from keystroke.paths import REPO_ROOT  # noqa: E402

THRESHOLDS_PATH = REPO_ROOT / "configs" / "thresholds.json"


def main() -> None:
    """Compute the median thresholds, print the per-fold realised rates, write the config."""
    final = json.loads((OUT / "choice.json").read_text())["final"]
    files = sorted((OUT / "scores" / final).glob("*.parquet"))
    per_fold = []
    for path in files:
        scores = pd.read_parquet(path)
        for k in ENROLL_KS:
            g = scores[scores["enroll_k"] == k]
            t = operating_thresholds(g["label"].to_numpy(), g["score"].to_numpy())
            per_fold.append({"fold": path.stem, "enroll_k": k, **t})
    table = pd.DataFrame(per_fold)
    frozen = {
        int(k): {target: float(np.median(g[target])) for target in ("tpr0.95", "tnr0.99")}
        for k, g in table.groupby("enroll_k")
    }
    realised = pd.concat(
        [realised_rates(pd.read_parquet(p), frozen).assign(fold=p.stem) for p in files],
        ignore_index=True,
    )
    print(table.to_string(index=False))
    print(
        realised.groupby(["enroll_k", "target"])[["tpr", "fpr"]]
        .agg(["mean", "min", "max"])
        .to_string(float_format=lambda v: f"{v:.4f}")
    )
    record = {
        "verifier": final,
        "rule": "median over the 10 development-CV folds of each fold's pooled threshold",
        "n_folds": len(files),
        "thresholds": {str(k): v for k, v in frozen.items()},
    }
    THRESHOLDS_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Wrote {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()
