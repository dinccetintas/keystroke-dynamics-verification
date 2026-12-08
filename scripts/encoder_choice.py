"""Encoder choice (decision 015): A3 against E1 (WCCN) on dev-CV, from saved D7 runs.

Decision 007 carries one encoder forward with decision 002's rule (ties go to the simpler model);
decision 008, item 9 made E1 the system's bar. The D7 runs compared A3 with E1 once, as a point
difference. This script completes that comparison without training anything:

1. E1 is refitted per fold on the training half (deterministic, as ``d7_runs.references`` does)
   and must reproduce its logged pooled AUC; its primary-scorer scores are kept.
2. A3 against E1 in both directions under decision 007's seed rules (``compare_seeded``; E1 is
   deterministic and is paired with every seed), with A3's own sd_seed and, as a check, with
   D7's decision sd_seed (A0's, 0.0077). Per-k fold signs are added (decision 002, rule 5).
3. Per fold and seed, the paired subject-bootstrap interval of A3 − E1 (1,000 replicates, the
   fold's number as the draw seed, as in ``d7_intervals.py``), from A3's saved scores.
4. Descriptive: every other external-data arm (A1, A2, shuffled labels) against E1.

Development subjects only. Saved D7 outputs are read from ``outputs/d7`` (restored from the
backup branch); E1's scores go to ``outputs/d7/scores``. Appended to ``docs/experiments.md``.
"""

import sys
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import d7_runs as d7  # noqa: E402
from d7_intervals import METRICS, saved_arm, score_path  # noqa: E402
from dev_baseline import LOG, commit_id  # noqa: E402
from transform_ablation import features  # noqa: E402

from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.bootstrap import N_BOOT, paired_difference_ci  # noqa: E402
from keystroke.eval.compare import POOLED, compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, score_fold, training_rows  # noqa: E402
from keystroke.models.inputs import Standardiser  # noqa: E402
from keystroke.models.linear import fit_wccn  # noqa: E402

E1_LOGGED = {10: 0.8607, 200: 0.9436}  # docs/experiments.md, entry "linear" (4 decimals)
D7_DECISION_SD = 0.0077  # A0's sd_seed, the D7 decision's (entry "d7")
OTHER_ARMS = {"A1": "a1", "A2": "a2", "shuffled labels": "shuf"}


def e1_runs(table, fold_list) -> pd.DataFrame:
    """Refit E1 per fold on the training half, keep its primary scores, return its metrics."""
    rows = []
    for fold in fold_list:
        tag = f"r{fold.repeat}h{fold.half}"
        train = training_rows(table, fold)  # refuses validation subjects
        x_train = features(train[TIMING_COLUMNS].to_numpy(), log=False)
        position = Standardiser.fit(x_train)
        wccn = fit_wccn(position.apply(x_train), train["subject"].to_numpy())
        scores, metrics, _ = score_fold(
            table, fold, lambda r, s=position, e=wccn: e.apply(s.apply(features(r, log=False)))
        )
        scores[PRIMARY].to_parquet(score_path("e1", None, tag))
        rows.append(
            metrics[metrics["scorer"] == PRIMARY].assign(repeat=fold.repeat, half=fold.half)
        )
    return pd.concat(rows, ignore_index=True)


def check_e1(frame: pd.DataFrame) -> dict[int, float]:
    """Refuse an E1 refit that does not reproduce the logged pooled AUC per k.

    Raises:
        RuntimeError: a per-k 10-fold mean differs from the logged value by 0.00005 or more.

    """
    pooled = frame[frame["view"] == POOLED].groupby("enroll_k")["auc"].mean()
    for k, logged in E1_LOGGED.items():
        if abs(pooled[k] - logged) >= 5e-5:
            raise RuntimeError(f"E1 at k = {k}: {pooled[k]:.6f}, logged {logged}.")
    return {int(k): float(v) for k, v in pooled.items()}


def per_k_folds(candidate: dict[int, pd.DataFrame], reference: pd.DataFrame) -> str:
    """Per k: seed-averaged 10-fold mean difference and folds positive (descriptive)."""

    def pooled(frame: pd.DataFrame) -> pd.Series:
        rows = frame[frame["view"] == POOLED]
        return rows.set_index(["repeat", "half", "enroll_k"])["auc"]

    cand = sum(pooled(f) for f in candidate.values()) / len(candidate)
    diff = cand - pooled(reference)
    parts = []
    for k, group in diff.groupby(level="enroll_k"):
        parts.append(f"k = {k}: {group.mean():+.4f}, {int((group > 0).sum())}/{len(group)} folds")
    return "; ".join(parts)


def interval(task: tuple[int, int, str]) -> pd.DataFrame:
    """One paired bootstrap of A3 − E1 on one fold for one A3 seed."""
    seed, number, tag = task
    result = paired_difference_ci(
        pd.read_parquet(score_path("e1", None, tag)),
        pd.read_parquet(score_path("a3", seed, tag)),
        n_boot=N_BOOT,
        seed=number,
    )
    return result.assign(seed=seed, fold=tag)


def main() -> None:
    """Refit E1, compare, bootstrap, print and log."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    e1 = e1_runs(table, fold_list)
    e1_k = check_e1(e1)
    a3 = saved_arm("a3", d7.A3_SEEDS, fold_list)
    e1_by_seed = {s: e1 for s in d7.A3_SEEDS}  # deterministic: paired with every seed
    sd_a3 = seed_sd(a3)

    tasks = [
        (seed, number, f"r{f.repeat}h{f.half}")
        for seed in d7.A3_SEEDS
        for number, f in enumerate(fold_list)
    ]
    with get_context("spawn").Pool(4) as pool:
        ci = pd.concat(pool.map(interval, tasks), ignore_index=True)
    ci.to_csv(d7.OUT / "intervals_e1.csv", index=False)

    lines = [
        f"## encoder-choice — A3 against E1 (WCCN) for decision 015, from saved D7 runs "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/encoder_choice.py`. No training: A3's (and A1's, A2's,"
        " the shuffled control's) saved final runs and scores; E1 refitted per fold on the"
        f' training half and checked against entry "linear" (k = 10 {e1_k[10]:.4f},'
        f" k = 200 {e1_k[200]:.4f}: reproduced). Primary scorer, pooled; E1 is deterministic and"
        " is paired with every seed.",
        "",
        "Decision 007's seed rules (`compare_seeded`):",
        "",
    ]
    checks = [
        ("A3 minus E1 (sd_seed A3's own)", a3, e1_by_seed, sd_a3),
        ("A3 minus E1 (sd_seed D7's decision value, A0's)", a3, e1_by_seed, D7_DECISION_SD),
        ("E1 minus A3 (sd_seed A3's own)", e1_by_seed, a3, sd_a3),
    ]
    for label, cand, ref, sd in checks:
        lines.append(d7.describe(label, compare_seeded(cand, ref, sd)))
    lines.append(f"  - Per k, A3 minus E1: {per_k_folds(a3, e1)}.")
    lines += ["", "Descriptive, other external-data arms against E1 (own sd_seed each):", ""]
    for name, prefix in OTHER_ARMS.items():
        runs = saved_arm(prefix, d7.A3_SEEDS, fold_list)
        ref = {s: e1 for s in runs}
        lines.append(d7.describe(f"{name} minus E1", compare_seeded(runs, ref, seed_sd(runs))))
    lines += [
        "",
        f"Paired subject-block bootstrap of A3 − E1 ({N_BOOT} replicates, 95% percentile"
        f" intervals, one per fold and A3 seed, {len(tasks)} in all):",
        "",
        "| enroll_k | metric | mean difference | mean per-fold interval | intervals above 0 |"
        " intervals below 0 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (k, metric), g in ci.groupby(["enroll_k", "metric"], sort=True):
        if metric not in METRICS:
            continue
        lines.append(
            f"| {k} | {metric} | {g['estimate'].mean():+.4f} | "
            f"[{g['low'].mean():+.4f}, {g['high'].mean():+.4f}] | "
            f"{int((g['low'] > 0).sum())}/{len(g)} | {int((g['high'] < 0).sum())}/{len(g)} |"
        )
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
