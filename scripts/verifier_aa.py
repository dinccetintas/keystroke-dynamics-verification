"""Decision 018, item 6: A/A threshold for one borderline ladder comparison.

Usage: ``uv run python scripts/verifier_aa.py CANDIDATE REFERENCE [--pairs 200]``.

The reference arm (E1 with that verifier) is scored twice per pair under two seeds, each
template fitted on its enrolment rows resampled with replacement (``resampled_fit``), on the same
10 folds; the A/A difference is the second arm minus the first. Decision 002's noise floor
(``noise_floor``: 3 x the sd of the 10-fold mean difference over pairs, rounded up to 0.001) is
written to ``outputs/p3/aa_thresholds.json`` under ``"CANDIDATE|REFERENCE"``; the ladder then uses
it for that comparison only. Each pair and fold is saved as it finishes (``outputs/p3/aa/``), so a
restart resumes. Development subjects only; ``--log`` appends the entry to ``docs/experiments.md``.
"""

import argparse
import json
import sys
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402
from verifier_ladder import AA_PATH, OUT  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.aa import noise_floor, resampled_fit  # noqa: E402
from keystroke.eval.compare import POOLED  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.verify.embedding import transformed_fit  # noqa: E402
from keystroke.verify.ladder import build_context, embedding_fit  # noqa: E402

N_PAIRS = 200


def run_pair(task: tuple[str, int, int]) -> pd.DataFrame:
    """One pair on one fold: pooled metric differences, second arm minus first."""
    reference, pair, number = task
    path = OUT / "aa" / reference / f"pair{pair}_fold{number}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    table = load_cmu()
    fold = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))[number]
    ctx = build_context(table, fold.train, fold.val)
    base = embedding_fit(reference, ctx)
    arms = []
    for seed in (2 * pair, 2 * pair + 1):
        fit = transformed_fit(resampled_fit(base, seed), ctx.e1)
        scores, _ = score_group(table, fold.val, fit)
        metrics = evaluate(scores)
        pooled = metrics[metrics["view"] == POOLED].set_index("enroll_k")
        arms.append(pooled[["auc", "eer", "fnr@tnr0.99", "fpr@tpr0.95"]])
    diff = arms[1] - arms[0]
    frame = (
        diff.reset_index()
        .melt(id_vars="enroll_k", var_name="metric", value_name="estimate")
        .assign(pair=pair, repeat=fold.repeat, half=fold.half)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def main() -> None:
    """Run the pairs, compute the threshold, store it for the ladder, print and log."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidate")
    parser.add_argument("reference")
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    tasks = [(args.reference, p, n) for p in range(args.pairs) for n in range(10)]
    with get_context("spawn").Pool(4) as pool:
        parts = []
        for done, part in enumerate(pool.imap_unordered(run_pair, tasks), start=1):
            parts.append(part)
            if done % 40 == 0:
                print(f"{done}/{len(tasks)}", flush=True)
    floor = noise_floor(pd.concat(parts, ignore_index=True))
    threshold = float(floor.loc["auc", "threshold"])
    stored = json.loads(AA_PATH.read_text()) if AA_PATH.exists() else {}
    stored[f"{args.candidate}|{args.reference}"] = threshold
    AA_PATH.write_text(json.dumps(stored, indent=2) + "\n")
    entry = "\n".join(
        [
            f"## p3-aa — A/A threshold for {args.candidate} minus {args.reference} "
            f"({date.today()}, commit `{commit_id()}`)",
            "",
            f"- Command: `uv run python scripts/verifier_aa.py {args.candidate} {args.reference}"
            f" --pairs {args.pairs}`. Decision 018, item 6: reference arm {args.reference} on E1,"
            " enrolment resampled under two seeds per pair, 10 folds, no bootstrap.",
            "",
            "```\n" + floor.to_string(float_format=lambda v: f"{v:.4f}") + "\n```",
            "",
            f"- Threshold for this comparison only: **{threshold:.3f}** (replaces 0.011).",
            "",
        ]
    )
    print(entry)
    if args.log:
        with LOG.open("a") as handle:
            handle.write("\n" + entry)


if __name__ == "__main__":
    main()
