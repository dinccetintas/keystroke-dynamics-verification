"""Does a group of baseline features carry identity? Drop it and compare on dev-CV.

Both arms use the scaled Manhattan baseline on the same 10 development folds. The candidate
keeps all 31 timing columns, the reference drops the named ones. Decision 002's rule decides
whether keeping them is really better. The result is printed and appended to
``docs/experiments.md``. Development subjects only.

Usage: ``uv run python scripts/feature_ablation.py --name enter --drop H.Return DD.l.Return
UD.l.Return``
"""

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.bootstrap import paired_difference_ci  # noqa: E402
from keystroke.eval.compare import compare_arms  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402
from keystroke.verify.columns import column_subset  # noqa: E402

LOG = Path("docs") / "experiments.md"


def _paired(pair: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    return paired_difference_ci(*pair)


def main() -> None:
    """Score both arms on every fold, apply the decision rule, print and log."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--drop", nargs="+", required=True, choices=TIMING_COLUMNS)
    args = parser.parse_args()
    keep = [i for i, column in enumerate(TIMING_COLUMNS) if column not in args.drop]

    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    full_metrics, reduced_metrics, pairs = [], [], []
    for fold in fold_list:
        full, _ = score_group(table, fold.val, ScaledManhattan.fit)
        reduced, _ = score_group(table, fold.val, column_subset(ScaledManhattan.fit, keep))
        tag = {"repeat": fold.repeat, "half": fold.half}
        full_metrics.append(evaluate(full).assign(**tag))
        reduced_metrics.append(evaluate(reduced).assign(**tag))
        pairs.append((reduced, full))

    with ProcessPoolExecutor(max_workers=4) as pool:
        cis = pd.concat(pool.map(_paired, pairs))
    ci = cis[cis["metric"] == "auc"].groupby("enroll_k")[["low", "high"]].mean()

    result = compare_arms(pd.concat(full_metrics), pd.concat(reduced_metrics))
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    lines = [
        f"## ablation-{args.name} — baseline with all 31 features vs without "
        f"{', '.join(args.drop)} ({date.today()}, commit `{commit}`)",
        "",
        f"- Command: `uv run python scripts/feature_ablation.py --name {args.name} --drop "
        f"{' '.join(args.drop)}`. Decision 002 rule; candidate = 31 features.",
        f"- Pooled AUC, mean over k, all-features minus reduced: "
        f"**{result.mean_difference:+.4f}**, positive in {result.folds_positive} of "
        f"{result.n_folds} folds. Verdict: **{result.verdict}**.",
        "- Per k: "
        + "; ".join(
            f"k = {k}: {d:+.4f} (mean per-fold paired 95% CI "
            f"[{ci.loc[k, 'low']:+.4f}, {ci.loc[k, 'high']:+.4f}])"
            for k, d in result.per_k.items()
        )
        + ".",
        "- Guardrails (worsening, all-features minus reduced): "
        + "; ".join(f"{m} {v:+.4f}" for m, v in result.guardrail_worsening.items())
        + ".",
    ]
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
