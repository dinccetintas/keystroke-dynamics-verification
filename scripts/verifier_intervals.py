"""Phase 3 reporting: paired subject-bootstrap intervals for the ladder (decision 018, item 8).

Reads the scores ``verifier_ladder.py`` saved (``outputs/p3/scores/``) and its choices
(``outputs/p3/choice.json``). For every arm it computes, per fold, ``paired_difference_ci``
(1,000 replicates; subject draws seeded by the fold's number, so every comparison on a fold uses
the same draws) against: the baseline, V0, its parent, and the reference its decision used.
Each result is saved as it finishes (``outputs/p3/intervals/``), so a restart resumes. The summary
gives the mean per-fold interval per k, as decision 007's reporting did. Development subjects only.
Run in the background: about 30 s per comparison and fold on one core, four processes.
"""

import json
import sys
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402
from verifier_ladder import OUT  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.bootstrap import N_BOOT, paired_difference_ci  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.verify.ladder import PARENT  # noqa: E402

INTERVALS = OUT / "intervals"


def read_choice() -> dict:
    """Return the ladder's recorded choices and deciding comparisons."""
    return json.loads((OUT / "choice.json").read_text())


def comparisons(choice: dict) -> list[tuple[str, str]]:
    """Return every (candidate, reference) pair the record asks for, without duplicates.

    Each arm against the baseline, V0 and its parent (V3's parent is the one-class winner, a
    normalised arm's parent is the arm), plus every deciding comparison as the ladder made it.
    """
    arms = [p.name for p in sorted((OUT / "scores").iterdir()) if p.name != "baseline"]
    parent = {**PARENT, "V3": choice["one_class"]}
    pairs = []
    for arm in arms:
        base = arm.partition("+")[0]
        for ref in ("baseline", "V0", base if "+" in arm else parent.get(arm)):
            if ref and ref != arm and (arm, ref) not in pairs:
                pairs.append((arm, ref))
    for step in choice["deciding"]:
        pair = (step["candidate"], step["reference"])
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def interval(task: tuple[str, str, int, str]) -> str:
    """One paired bootstrap ``cand - ref`` on one fold, saved to disk."""
    cand, ref, number, tag = task
    path = INTERVALS / f"{cand}__{ref}__{tag}.parquet"
    if not path.exists():
        result = paired_difference_ci(
            pd.read_parquet(OUT / "scores" / ref / f"{tag}.parquet"),
            pd.read_parquet(OUT / "scores" / cand / f"{tag}.parquet"),
            n_boot=N_BOOT,
            seed=number,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        result.assign(candidate=cand, reference=ref, fold=tag).to_parquet(path)
    return path.name


def main() -> None:
    """Compute every missing interval in parallel, then print and log the summary."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    pairs = comparisons(read_choice())
    tasks = [
        (cand, ref, number, f"r{f.repeat}h{f.half}")
        for cand, ref in pairs
        for number, f in enumerate(fold_list)
    ]
    print(f"{len(pairs)} comparisons x {len(fold_list)} folds = {len(tasks)} intervals", flush=True)
    with get_context("spawn").Pool(4) as pool:
        for done, name in enumerate(pool.imap_unordered(interval, tasks), start=1):
            print(f"{done}/{len(tasks)} {name}", flush=True)

    frames = pd.concat([pd.read_parquet(p) for p in INTERVALS.glob("*.parquet")], ignore_index=True)
    auc = frames[frames["metric"] == "auc"]
    summary = (
        auc.groupby(["candidate", "reference", "enroll_k"])
        .agg(
            estimate=("estimate", "mean"),
            low=("low", "mean"),
            high=("high", "mean"),
            below=("high", lambda h: int((h < 0).sum())),
            above=("low", lambda lo: int((lo > 0).sum())),
        )
        .reset_index()
    )
    lines = [
        f"## p3-intervals — paired subject-bootstrap intervals for p3-ladder "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/verifier_intervals.py --log`. Per fold, 1,000"
        " replicates, draws seeded by the fold's number; pooled AUC difference (candidate minus"
        " reference); mean of the 10 per-fold intervals; folds whose interval lies wholly below"
        " or above zero.",
        "",
        "| candidate | reference | enroll_k | mean difference | mean interval | below 0 "
        "| above 0 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.candidate} | {row.reference} | {row.enroll_k} | {row.estimate:+.4f} | "
            f"[{row.low:+.4f}, {row.high:+.4f}] | {row.below} | {row.above} |"
        )
    entry = "\n".join(lines) + "\n"
    print(entry)
    (OUT / "intervals_entry.md").write_text(entry)
    if "--log" in sys.argv:
        with LOG.open("a") as handle:
            handle.write("\n" + entry)


if __name__ == "__main__":
    main()
