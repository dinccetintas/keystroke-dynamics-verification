"""D7 reporting: decision 007's per-fold paired subject-bootstrap intervals for every arm.

``d7_runs.py`` saved metrics only, and the paired bootstrap needs trial-level scores. This script
re-runs A0's and A3's final fine-tunes with the same seeds, refuses to go on unless every
re-run reproduces the saved metrics exactly (a determinism check), and keeps the primary
scorer's scores. The zero-shot encoder and the baseline are re-scored. Then, per fold and per
seed pairing, ``paired_difference_ci`` (1,000 replicates, subject draws seeded by the fold's
number, so every comparison on a fold uses the same draws) gives the intervals decision 007's
"Reporting" asks for: each arm against the baseline and against A0. The decision itself is not
changed; it is recomputed from the saved runs as a check. Scores go to ``outputs/d7/scores/``
(not committed). Development subjects only; appended to ``docs/experiments.md``.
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
from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.bootstrap import N_BOOT, paired_difference_ci  # noqa: E402
from keystroke.eval.compare import compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, run_fold, score_fold, training_rows  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.pretrain import from_pretrained  # noqa: E402
from keystroke.models.tensors import TimingScaler, encoder_arrays, windows_from_cmu_rows  # noqa: E402
from keystroke.models.train import TrainConfig, embed  # noqa: E402
from keystroke.models.windows import concat_windows, external_windows  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402

SCORES = d7.OUT / "scores"
A3_CONFIG = d7.Config(2000, 1e-3)  # chosen by d7_runs.py's grid (docs/experiments.md, "d7")
COMPARISONS = [  # (label, other, base, seeds); the interval is other - base
    ("A3 − A0", "a3", "a0", d7.A3_SEEDS),
    ("A3 − baseline", "a3", "baseline", d7.A3_SEEDS),
    ("A0 − baseline", "a0", "baseline", d7.A0_SEEDS),
    ("A3 zero-shot − baseline", "a3zs", "baseline", d7.A3_SEEDS),
    ("A3 zero-shot − A0", "a3zs", "a0", d7.A3_SEEDS),
]
METRICS = ("auc", "eer", "fnr@tnr0.99")


def score_path(arm: str, seed: int | None, tag: str) -> Path:
    """Where one arm's primary scores on one fold are kept."""
    return SCORES / (f"{arm}_{tag}.parquet" if seed is None else f"{arm}_seed{seed}_{tag}.parquet")


def check_same(saved: pd.DataFrame, metrics: pd.DataFrame, name: str) -> None:
    """Refuse a re-run whose metrics differ from the saved run's.

    Raises:
        RuntimeError: any metric of the re-run differs from the saved one.

    """
    columns = ["scorer", "view", "enroll_k", "auc", "eer", "fnr@tnr0.99"]
    keys = ["scorer", "view", "enroll_k"]
    a = saved[columns].sort_values(keys, ignore_index=True)
    b = metrics[columns].sort_values(keys, ignore_index=True)
    if not a[keys].equals(b[keys]) or not np.allclose(
        a[columns[3:]].to_numpy(), b[columns[3:]].to_numpy(), rtol=0, atol=1e-12
    ):
        raise RuntimeError(f"{name}: the re-run does not reproduce the saved metrics.")


def make_scores(table, fold_list, scaler) -> int:
    """Re-run or re-score every arm on every fold; return how many runs were checked."""
    SCORES.mkdir(parents=True, exist_ok=True)
    checked = 0
    for fold in fold_list:
        tag = f"r{fold.repeat}h{fold.half}"
        path = score_path("baseline", None, tag)
        if not path.exists():
            score_group(table, fold.val, ScaledManhattan.fit)[0].to_parquet(path)
        jobs = [("a0", s, GRUEncoder, d7.A0_CONFIG, None) for s in d7.A0_SEEDS]
        for seed in d7.A3_SEEDS:
            state = torch.load(d7.OUT / f"a3_seed{seed}.pt")
            jobs.append(("a3", seed, from_pretrained(state), A3_CONFIG, scaler))
            path = score_path("a3zs", seed, tag)
            if not path.exists():
                training_rows(table, fold)
                encoder = from_pretrained(state)(0)
                scores, _, _ = score_fold(
                    table,
                    fold,
                    lambda r, e=encoder: embed(e, encoder_arrays(windows_from_cmu_rows(r), scaler)),
                )
                scores[PRIMARY].to_parquet(path)
        for arm, seed, factory, config, arm_scaler in jobs:
            path = score_path(arm, seed, tag)
            if path.exists():
                continue
            train = TrainConfig(config.steps, config.lr, d7.P, d7.K, seed)
            result = run_fold(table, fold, factory, train, arm_scaler)
            check_same(
                pd.read_csv(d7.OUT / f"{arm}_seed{seed}_{tag}.csv"), result.metrics, path.name
            )
            result.scores[PRIMARY].to_parquet(path)
            checked += 1
            print(f"reproduced {path.name}", flush=True)
    return checked


def interval(task: tuple[str, str, str, int | None, int, str]) -> pd.DataFrame:
    """One paired bootstrap: ``other - base`` on one fold for one seed pairing."""
    label, other, base, seed, number, tag = task
    base_seed = None if base == "baseline" else seed
    result = paired_difference_ci(
        pd.read_parquet(score_path(base, base_seed, tag)),
        pd.read_parquet(score_path(other, seed, tag)),
        n_boot=N_BOOT,
        seed=number,
    )
    return result.assign(comparison=label, seed=seed, fold=tag)


def saved_arm(prefix: str, seeds, fold_list) -> dict[int, pd.DataFrame]:
    """Primary-scorer rows of one arm's saved runs, by seed."""
    runs = {}
    for seed in seeds:
        parts = [
            pd.read_csv(d7.OUT / f"{prefix}_seed{seed}_r{f.repeat}h{f.half}.csv").assign(
                seed=seed, repeat=f.repeat, half=f.half
            )
            for f in fold_list
        ]
        frame = pd.concat(parts, ignore_index=True)
        runs[seed] = frame[frame["scorer"] == PRIMARY]
    return runs


def main() -> None:
    """Reproduce, bootstrap, summarise, print and log."""
    torch.set_num_threads(4)
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    train = [external_windows(name, "train")[0] for name in d7.SOURCES]
    scaler = TimingScaler.fit(concat_windows(train))
    start = time.perf_counter()
    checked = make_scores(table, fold_list, scaler)
    rerun_minutes = (time.perf_counter() - start) / 60

    a0, a3 = saved_arm("a0", d7.A0_SEEDS, fold_list), saved_arm("a3", d7.A3_SEEDS, fold_list)
    decision = compare_seeded(a3, a0, max(seed_sd(a0), seed_sd(a3)))

    tasks = [
        (label, other, base, seed, number, f"r{f.repeat}h{f.half}")
        for label, other, base, seeds in COMPARISONS
        for seed in seeds
        for number, f in enumerate(fold_list)
    ]
    start = time.perf_counter()
    with get_context("spawn").Pool(4) as pool:  # no fork after torch threads
        ci = pd.concat(pool.map(interval, tasks), ignore_index=True)
    boot_minutes = (time.perf_counter() - start) / 60
    ci.to_csv(d7.OUT / "intervals.csv", index=False)

    lines = [
        f"## d7-intervals — decision 007's paired subject-bootstrap intervals for D7 "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/d7_intervals.py`. A0's and A3's final runs re-run with "
        f"their seeds: {checked} runs re-run in this call, each reproducing the saved metrics "
        f"exactly (otherwise the script stops); {rerun_minutes:.0f} min. Primary scorer, pooled. "
        f"Paired subject-block bootstrap, {N_BOOT} replicates, 95% percentile intervals, one per "
        f"fold and seed pairing ({len(tasks)} in all, {boot_minutes:.0f} min).",
        f"- Decision recomputed from the saved runs (with the new fold-coverage check): A3 − A0 "
        f"{decision.mean_difference:+.4f}, threshold {decision.threshold:.4f}, "
        f"**{decision.verdict}** (unchanged).",
        "",
        "| comparison | enroll_k | metric | mean difference | mean per-fold interval | "
        "intervals above 0 | intervals below 0 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, *_ in COMPARISONS:
        part = ci[ci["comparison"] == label]
        for (k, metric), g in part.groupby(["enroll_k", "metric"], sort=True):
            if metric not in METRICS:
                continue
            lines.append(
                f"| {label} | {k} | {metric} | {g['estimate'].mean():+.4f} | "
                f"[{g['low'].mean():+.4f}, {g['high'].mean():+.4f}] | "
                f"{int((g['low'] > 0).sum())}/{len(g)} | {int((g['high'] < 0).sum())}/{len(g)} |"
            )
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
