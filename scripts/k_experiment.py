"""D5b: decision 009's K experiment for A0 (CMU only), on all 10 development folds.

K ∈ {2, 4, 11}, P = 12, learning rate 0.0003 (decision 010's choice for K = 4), steps 500 × 4 / K so
every arm sees the same number of windows; 5 seeds paired by index. Primary scorer; the panel and
MAP@R are logged. Decision 009's rule: K = 2 or 11 replaces K = 4 only if really better under
decision 007's seed rules with sd_seed the largest of the three arms'. Runs are saved one by one to
``outputs/d5b/`` (not committed) so an interrupted run resumes. These runs are never reused for
decision 007's A0. Development subjects only; appended to ``docs/experiments.md``.
"""

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, run_fold  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.train import TrainConfig  # noqa: E402

KS = (2, 4, 11)
DEFAULT_K = 4
SEEDS = (0, 1, 2, 3, 4)
P, LR, BASE_STEPS = 12, 3e-4, 500
OUT = Path("outputs") / "d5b"


def steps_for(k: int) -> int:
    """Return the steps giving every K as many windows as 500 steps at K = 4."""
    return round(BASE_STEPS * DEFAULT_K / k)


def run_all(table: pd.DataFrame) -> pd.DataFrame:
    """Every K × seed × fold, resuming from saved runs."""
    OUT.mkdir(parents=True, exist_ok=True)
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    parts = []
    for k in KS:
        for seed in SEEDS:
            for fold in fold_list:
                path = OUT / f"k{k}_seed{seed}_r{fold.repeat}h{fold.half}.csv"
                if not path.exists():
                    start = time.perf_counter()
                    config = TrainConfig(steps_for(k), LR, P, k, seed)
                    result = run_fold(table, fold, GRUEncoder, config)
                    result.metrics.assign(
                        k=k,
                        seed=seed,
                        repeat=fold.repeat,
                        half=fold.half,
                        map_at_r=result.map_at_r,
                        final_loss=float(np.mean(result.losses[-50:])),
                        seconds=time.perf_counter() - start,
                    ).to_csv(path, index=False)
                    print(f"done {path.name}", flush=True)
                parts.append(pd.read_csv(path))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    """Run, compare, print and log."""
    torch.set_num_threads(4)
    table = load_cmu()
    runs = run_all(table)
    primary = runs[runs["scorer"] == PRIMARY]
    by_arm = {k: {s: g for s, g in primary[primary["k"] == k].groupby("seed")} for k in KS}
    sd = max(seed_sd(by_arm[k]) for k in KS)

    minutes = runs.groupby(["k", "seed", "repeat", "half"])["seconds"].first().sum() / 60
    lines = [
        f"## d5b — decision 009: K ∈ {{2, 4, 11}} for A0 ({date.today()}, commit `{commit_id()}`)",
        "",
        f"- Command: `uv run python scripts/k_experiment.py`. P = {P}, lr {LR:g}, steps "
        f"500 × 4 / K ({', '.join(f'K={k}: {steps_for(k)}' for k in KS)}), seeds "
        f"{list(SEEDS)}, 10 folds. Wall-clock {minutes:.0f} min.",
        "",
        "| K | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | MAP@R |"
        " final loss |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for k in KS:
        pooled = primary[(primary["k"] == k) & (primary["view"] == POOLED)]
        per_k = pooled.groupby("enroll_k")["auc"].mean()
        seed_means = pooled.groupby("seed")["auc"].mean()
        one = runs[runs["k"] == k].groupby(["seed", "repeat", "half"]).first()
        lines.append(
            f"| {k} | {per_k[10]:.4f} | {per_k[200]:.4f} | {seed_means.mean():.4f} "
            f"({seed_means.std(ddof=1):.4f}) | {pooled['eer'].mean():.4f} | "
            f"{pooled['fnr@tnr0.99'].mean():.4f} | {one['map_at_r'].mean():.4f} | "
            f"{one['final_loss'].mean():.3f} |"
        )
    lines += ["", f"- sd_seed (largest of the three arms): {sd:.4f}.", ""]
    for k in (2, 11):
        r = compare_seeded(by_arm[k], by_arm[DEFAULT_K], sd)
        guards = ", ".join(f"{m} {v:+.4f}" for m, v in r.guardrail_worsening.items())
        lines.append(
            f"- K = {k} minus K = 4: **{r.mean_difference:+.4f}** (threshold {r.threshold:.4f}), "
            f"folds positive {r.folds_positive}/10, seed pairings positive {r.seeds_positive}/"
            f"{r.n_seeds}, **{r.verdict}** (k = 10: {r.per_k[10]:+.4f}, k = 200: "
            f"{r.per_k[200]:+.4f}; guardrail worsening: {guards})."
        )
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
