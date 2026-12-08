"""Decision 010's C − B pooling test, as decision 016 carries it out (development folds only).

C (mean and standard deviation over the 10 GRU outputs) is A0's pooling; B is the mean only.
Arm C is A0's saved final runs (seeds 100-104, 500 steps, lr 0.0003, P = 12, K = 4; entry
"d7"); one of them is re-run first and must reproduce its saved metrics exactly. Arm B is the
same recipe with ``GRUEncoder(pooling="mean")``: same seeds, so the same batches, masks and
key/GRU initialisation; only the pooling and the projection's input size differ.

Decision: B − C under decision 007's seed rules (sd_seed the larger of the two arms'); B
replaces C only if that is real. C − B is reported too, with per-k fold signs, and the paired
subject-bootstrap interval of B − C per fold and seed (1,000 replicates; the fold's number as
the draw seed, as in ``d7_intervals.py``).

Every B run is saved as it finishes (metrics, primary scores, weights) under ``outputs/cb/``
(not committed), so an interrupted run resumes where it stopped. Needs ``outputs/d7`` restored
from the backup branch. Evaluation subjects are never loaded. Appended to
``docs/experiments.md``.
"""

import sys
import time
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import d7_runs as d7  # noqa: E402
from d7_intervals import METRICS, check_same, saved_arm  # noqa: E402
from d7_intervals import score_path as d7_score_path  # noqa: E402
from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.bootstrap import N_BOOT, paired_difference_ci  # noqa: E402
from keystroke.eval.compare import POOLED, compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, run_fold  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.train import TrainConfig  # noqa: E402

OUT = Path("outputs") / "cb"
SEEDS = d7.A0_SEEDS
CONFIG = d7.A0_CONFIG  # 500 steps, lr 0.0003 (decision 010)


def train_config(seed: int) -> TrainConfig:
    """A0's training configuration for one seed."""
    return TrainConfig(CONFIG.steps, CONFIG.lr, d7.P, d7.K, seed)


def check_c(table, fold) -> None:
    """Re-run C (A0) for the first seed on ``fold``; refuse to go on unless it reproduces."""
    tag = f"r{fold.repeat}h{fold.half}"
    result = run_fold(table, fold, GRUEncoder, train_config(SEEDS[0]))
    check_same(pd.read_csv(d7.OUT / f"a0_seed{SEEDS[0]}_{tag}.csv"), result.metrics, tag)


def run_b(table, fold, seed: int) -> None:
    """Train and score B on one fold for one seed; save metrics, primary scores and weights."""
    tag = f"r{fold.repeat}h{fold.half}"
    path = OUT / f"b_seed{seed}_{tag}.csv"
    if path.exists():
        return
    made = {}

    def factory(s: int) -> GRUEncoder:
        made["encoder"] = GRUEncoder(s, pooling="mean")
        return made["encoder"]

    start = time.perf_counter()
    result = run_fold(table, fold, factory, train_config(seed))
    torch.save(made["encoder"].state_dict(), OUT / f"b_seed{seed}_{tag}.pt")
    result.scores[PRIMARY].to_parquet(OUT / f"b_seed{seed}_{tag}.parquet")
    result.metrics.assign(
        map_at_r=result.map_at_r,
        final_loss=float(np.mean(result.losses[-50:])),
        seconds=time.perf_counter() - start,
    ).to_csv(path, index=False)  # written last: its presence marks a complete run
    print(f"done {path.name}", flush=True)


def interval(task: tuple[int, int, str]) -> pd.DataFrame:
    """One paired bootstrap of B − C on one fold for one seed."""
    seed, number, tag = task
    result = paired_difference_ci(
        pd.read_parquet(d7_score_path("a0", seed, tag)),
        pd.read_parquet(OUT / f"b_seed{seed}_{tag}.parquet"),
        n_boot=N_BOOT,
        seed=number,
    )
    return result.assign(seed=seed, fold=tag)


def per_k_seeded(candidate: dict[int, pd.DataFrame], reference: dict[int, pd.DataFrame]) -> str:
    """Per k: seed-averaged 10-fold mean AUC difference and folds positive (descriptive)."""

    def averaged(runs: dict[int, pd.DataFrame]) -> pd.Series:
        rows = [r[r["view"] == POOLED].set_index(["repeat", "half", "enroll_k"])["auc"]
                for r in runs.values()]  # fmt: skip
        return sum(rows) / len(rows)

    diff = averaged(candidate) - averaged(reference)
    return "; ".join(
        f"k = {k}: {g.mean():+.4f}, {int((g > 0).sum())}/{len(g)} folds"
        for k, g in diff.groupby(level="enroll_k")
    )


def saved_b(fold_list) -> dict[int, pd.DataFrame]:
    """Primary-scorer rows of B's saved runs, by seed."""
    runs = {}
    for seed in SEEDS:
        parts = [
            pd.read_csv(OUT / f"b_seed{seed}_r{f.repeat}h{f.half}.csv").assign(
                seed=seed, repeat=f.repeat, half=f.half
            )
            for f in fold_list
        ]
        frame = pd.concat(parts, ignore_index=True)
        runs[seed] = frame[frame["scorer"] == PRIMARY]
    return runs


def main() -> None:
    """Check C, run B, compare, bootstrap, print and log."""
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    check_c(table, fold_list[0])
    print("C reproduced", flush=True)
    start = time.perf_counter()
    for seed in SEEDS:
        for fold in fold_list:
            run_b(table, fold, seed)
    train_minutes = (time.perf_counter() - start) / 60

    b, c = saved_b(fold_list), saved_arm("a0", SEEDS, fold_list)
    sd = max(seed_sd(b), seed_sd(c))
    decision = compare_seeded(b, c, sd)
    reverse = compare_seeded(c, b, sd)

    tasks = [(s, n, f"r{f.repeat}h{f.half}") for s in SEEDS for n, f in enumerate(fold_list)]
    with get_context("spawn").Pool(4) as pool:  # no fork after torch threads
        ci = pd.concat(pool.map(interval, tasks), ignore_index=True)
    ci.to_csv(OUT / "intervals.csv", index=False)

    losses = {s: np.mean([r["final_loss"].iloc[0] for _, r in b[s].groupby(["repeat", "half"])])
              for s in SEEDS}  # fmt: skip
    lines = [
        f"## cb — decision 010's C − B pooling test, as decision 016 carries it out "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/c_minus_b.py`. C = A0's saved final runs (entry"
        f' "d7"; seed {SEEDS[0]} on fold r0h0 re-run first and reproduced exactly). B = the same'
        f" recipe with mean-only pooling (500 steps, lr 0.0003, P = 12, K = 4, seeds"
        f" {list(SEEDS)}), {len(SEEDS) * len(fold_list)} runs, {train_minutes:.0f} min in this"
        " call."
        " Primary scorer, pooled.",
        "- B's final training loss (last 50 steps, mean over folds) per seed: "
        + ", ".join(f"{s}: {v:.3f}" for s, v in losses.items())
        + ".",
        f"- sd_seed: B {seed_sd(b):.4f}, C {seed_sd(c):.4f}; decision sd_seed {sd:.4f}.",
        "",
        "Decision 007's seed rules (`compare_seeded`):",
        "",
        d7.describe("B minus C (decision: B replaces C only if real)", decision),
        d7.describe("C minus B", reverse),
        f"  - Per k, B minus C (seed-averaged): {per_k_seeded(b, c)}.",
        "",
        f"Paired subject-block bootstrap of B − C ({N_BOOT} replicates, 95% percentile"
        f" intervals, one per fold and seed, {len(tasks)} in all):",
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
