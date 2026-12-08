"""D5: decision 010's tuning grid for the GRU encoder (A0) on the inner split.

Learning rate {0.001, 0.0003} × steps {500, 2000}, K = 4, P = 12, 3 seeds each (12 runs). Each
run trains on the 12 inner-training subjects and scores the 5 inner-validation subjects with the
primary scorer (``run_fold``; the 5 are each other's only impostors). The configuration is chosen
by ``keystroke.eval.tuning.choose``. Only the tuning fold's training half is touched: no dev-CV
validation subject and no evaluation subject. Appended to ``docs/experiments.md``.
"""

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, run_fold  # noqa: E402
from keystroke.eval.inner import INNER_PATH, load_inner, tuning_fold  # noqa: E402
from keystroke.eval.tuning import Config, choose  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.train import TrainConfig  # noqa: E402

GRID = [Config(steps, lr) for steps in (500, 2000) for lr in (1e-3, 3e-4)]
SEEDS = (0, 1, 2)
P, K = 12, 4


def main() -> None:
    """Run the grid, choose, print and log."""
    table = load_cmu()
    outer = tuning_fold(folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique()))))
    inner = load_inner(INNER_PATH, outer)
    rows, scores = [], {c: [] for c in GRID}
    for config in GRID:
        for seed in SEEDS:
            start = time.perf_counter()
            result = run_fold(
                table, inner, GRUEncoder, TrainConfig(config.steps, config.lr, P, K, seed)
            )
            seconds = time.perf_counter() - start
            m = result.metrics
            pooled = m[(m["scorer"] == PRIMARY) & (m["view"] == POOLED)].set_index("enroll_k")
            auc = float(pooled["auc"].mean())
            scores[config].append(auc)
            first, last = np.mean(result.losses[:50]), np.mean(result.losses[-50:])
            rows.append(
                f"| {config.steps} | {config.lr:g} | {seed} | {pooled.loc[10, 'auc']:.4f} | "
                f"{pooled.loc[200, 'auc']:.4f} | {auc:.4f} | {result.map_at_r:.4f} | "
                f"{first:.3f} → {last:.3f} | {seconds:.0f} |"
            )
            print(rows[-1], flush=True)

    chosen = choose(scores)
    means = {c: float(np.mean(v)) for c, v in scores.items()}
    best = max(means, key=means.get)
    summary = [
        f"| {c.steps} | {c.lr:g} | {means[c]:.4f} | {np.std(scores[c], ddof=1):.4f} |" for c in GRID
    ]
    lines = [
        f"## gru-grid — decision 010 grid on the inner split "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/gru_grid.py`. A0 (CMU only), GRU 2 × 64 bidirectional, "
        f"pooling C, P = {P}, K = {K}, Adam, seeds {list(SEEDS)}. Train: 12 inner subjects; score: "
        "5 inner-validation subjects (`configs/inner_split.json`), primary scorer, pooled AUC.",
        "",
        "| steps | lr | seed | AUC k=10 | AUC k=200 | AUC mean over k | MAP@R |"
        " loss first 50 → last 50 | s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        "| steps | lr | seed-mean AUC | seed sd |",
        "| --- | --- | --- | --- |",
        *summary,
        "",
        f"- Best seed-mean: steps {best.steps}, lr {best.lr:g}. **Chosen (decision 010 tie rule): "
        f"steps {chosen.steps}, lr {chosen.lr:g}.**",
    ]
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
