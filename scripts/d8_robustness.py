"""D8: how the verifiers degrade when test timings are missing or noisy (decision 017).

The development table is perturbed once per axis, level and draw (``keystroke.eval.perturb``):
missing intervals (p), noise on every event time (sigma, seconds) and clock quantisation (grid,
seconds); three draws per level, common random numbers across the levels of an axis. Every
model fits its templates on clean enrolment attempts and scores the perturbed test attempts of
the same copy (``score_group(test_table=...)``), so all comparisons are paired.

Models, per fold of the development CV (evaluation subjects are never loaded):

- the baseline (scaled Manhattan, observed features only, rescaled to 31);
- E1 (WCCN on the 19 encoder inputs) with mean fill (a) and conditional-mean fill (b);
- A0 in decision 008 item 5's four arms (default, no indicator, no training-time masking,
  neither), seeds 100-102;
- A3, fine-tuned again from the saved D7 pre-trainings, seeds 100-102.

Encoders use the primary scorer. Clean results must reproduce the logged ones (baseline, E1)
or the saved D7 runs exactly (A0 default, A3); otherwise the script stops. Each run is saved as
it finishes (metrics per level and draw; GRU weights) under ``outputs/d8/`` (not committed), so
an interrupted call resumes. Decisions (decision 017): E1 (b) against (a) under decision 002;
item 5 under decision 007's seed rules. Appended to ``docs/experiments.md``.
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

import d7_runs as d7  # noqa: E402
from d7_intervals import A3_CONFIG, check_same  # noqa: E402
from dev_baseline import LOG, commit_id  # noqa: E402
from encoder_choice import E1_LOGGED  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, compare_arms, compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import (  # noqa: E402
    PRIMARY,
    SCORERS,
    _CachedEmbedding,
    fit_e1,
    training_windows,
)
from keystroke.eval.perturb import ENCODER_INTERVALS, perturb  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.pretrain import from_pretrained  # noqa: E402
from keystroke.models.sampler import PKSampler  # noqa: E402
from keystroke.models.tensors import TimingScaler, encoder_arrays, windows_from_cmu_rows  # noqa: E402
from keystroke.models.train import TrainConfig, embed, train_encoder  # noqa: E402
from keystroke.models.windows import concat_windows, external_windows  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402
from keystroke.verify.embedding import transformed_fit  # noqa: E402

OUT = Path("outputs") / "d8"
LEVELS = {
    "missing": (0.1, 0.2, 0.3, 0.5),
    "noise": (0.005, 0.01, 0.02, 0.04),
    "quantise": (0.008, 0.016),
}
DRAWS = (0, 1, 2)
SEEDS = (100, 101, 102)
ARMS = {  # name: (indicator channels read, training-time masking)
    "default": (True, True),
    "no_indicator": (False, True),
    "no_masking": (True, False),
    "neither": (False, False),
}
BASELINE_LOGGED = {10: 0.7924, 200: 0.9150}  # docs/experiments.md, entry "baseline"
METRIC_COLUMNS = ["view", "enroll_k", "auc", "eer", "fnr@tnr0.99"]


def perturbed_tables(table: pd.DataFrame) -> list[tuple[str, float, int, pd.DataFrame | None]]:
    """``(axis, level, draw, test_table)`` for the clean case and every perturbed copy."""
    x = table[TIMING_COLUMNS].to_numpy()
    out: list[tuple[str, float, int, pd.DataFrame | None]] = [("clean", 0.0, 0, None)]
    for axis, levels in LEVELS.items():
        for level in levels:
            for draw in DRAWS:
                copy = table.copy()
                copy[TIMING_COLUMNS] = perturb(x, axis, level, seed=draw)
                out.append((axis, level, draw, copy))
    return out


def curve(table, tables, fold, fit) -> pd.DataFrame:
    """Metrics of one fitted verifier on ``fold.val`` at every level and draw."""
    parts = []
    for axis, level, draw, test_table in tables:
        scores, _ = score_group(table, fold.val, fit, test_table=test_table)
        parts.append(evaluate(scores)[METRIC_COLUMNS].assign(axis=axis, level=level, draw=draw))
    return pd.concat(parts, ignore_index=True).assign(repeat=fold.repeat, half=fold.half)


def check_logged(frame: pd.DataFrame, logged: dict[int, float], name: str) -> None:
    """Refuse clean results whose per-k 10-fold mean pooled AUC differs from the log.

    Raises:
        RuntimeError: a per-k mean differs from the logged value by 0.00005 or more.

    """
    clean = frame[(frame["axis"] == "clean") & (frame["view"] == POOLED)]
    means = clean.groupby("enroll_k")["auc"].mean()
    for k, value in logged.items():
        if abs(means[k] - value) >= 5e-5:
            raise RuntimeError(f"{name} at k = {k}: {means[k]:.6f}, logged {value}.")


def deterministic_runs(table, tables, fold_list) -> pd.DataFrame:
    """Baseline and E1 (a, b) curves on every fold; cached in one file."""
    path = OUT / "deterministic.csv"
    if path.exists():
        return pd.read_csv(path)
    parts = []
    for fold in fold_list:
        parts.append(curve(table, tables, fold, ScaledManhattan.fit).assign(model="baseline"))
        for name, fill in (("e1_a", "mean"), ("e1_b", "conditional")):
            model = fit_e1(table, fold, fill)  # training half only; refuses validation subjects
            fit = transformed_fit(SCORERS[PRIMARY], _CachedEmbedding(model))
            parts.append(curve(table, tables, fold, fit).assign(model=name))
        print(f"deterministic r{fold.repeat}h{fold.half}", flush=True)
    frame = pd.concat(parts, ignore_index=True).assign(seed=-1)
    check_logged(frame[frame["model"] == "baseline"], BASELINE_LOGGED, "baseline")
    for name in ("e1_a", "e1_b"):
        check_logged(frame[frame["model"] == name], E1_LOGGED, name)
    frame.to_csv(path, index=False)
    return frame


def gru_run(table, tables, fold, model: str, seed: int, ext) -> None:
    """Train (or reload) one GRU on ``fold.train`` and save its curve on ``fold.val``.

    ``model`` is an item-5 arm name for A0 or ``"a3"``; ``ext`` holds A3's external scaler.
    The training steps are ``run_fold``'s, so the default arm and A3 reproduce D7.

    Raises:
        RuntimeError: the default arm or A3 does not reproduce its saved D7 metrics.

    """
    tag = f"r{fold.repeat}h{fold.half}"
    path = OUT / f"{model}_seed{seed}_{tag}.csv"
    if path.exists():
        return
    windows = training_windows(table, fold)
    if model == "a3":
        scaler, config, mask = ext, A3_CONFIG, True
        factory = from_pretrained(torch.load(d7.OUT / f"a3_seed{seed}.pt"))
    else:
        indicators, mask = ARMS[model]
        scaler, config = TimingScaler.fit(windows), d7.A0_CONFIG
        factory = lambda s, i=indicators: GRUEncoder(s, indicators=i)  # noqa: E731
    encoder = factory(seed)
    weights = OUT / f"{model}_seed{seed}_{tag}.pt"
    start = time.perf_counter()
    if weights.exists():
        encoder.load_state_dict(torch.load(weights))
    else:
        arrays = encoder_arrays(windows, scaler)
        sampler = PKSampler(windows.subject, windows.unit, d7.P, d7.K, seed)
        train = TrainConfig(config.steps, config.lr, d7.P, d7.K, seed, mask=mask)
        train_encoder(encoder, arrays, sampler, train)
        torch.save(encoder.state_dict(), weights)
    encoder.eval()
    cached = _CachedEmbedding(
        lambda r: embed(encoder, encoder_arrays(windows_from_cmu_rows(r), scaler))
    )
    frame = curve(table, tables, fold, transformed_fit(SCORERS[PRIMARY], cached))
    if model in ("default", "a3"):
        saved = pd.read_csv(d7.OUT / f"{'a0' if model == 'default' else 'a3'}_seed{seed}_{tag}.csv")
        clean = frame[frame["axis"] == "clean"].assign(scorer=PRIMARY)
        check_same(saved[saved["scorer"] == PRIMARY], clean, path.name)
    frame.assign(model=model, seed=seed, seconds=time.perf_counter() - start).to_csv(
        path, index=False
    )  # written last: its presence marks a complete run
    print(f"done {path.name}", flush=True)


def per_level(frame: pd.DataFrame) -> pd.DataFrame:
    """Pooled rows averaged over draws: one row per model, seed, fold, axis, level and k."""
    keys = ["model", "seed", "repeat", "half", "axis", "level", "enroll_k"]
    pooled = frame[frame["view"] == POOLED]
    return pooled.groupby(keys, as_index=False)[["auc", "eer", "fnr@tnr0.99"]].mean()


def decision_frame(levels: pd.DataFrame, model: str, seed: int, axis: str, which) -> pd.DataFrame:
    """Per-fold metrics averaged over the chosen levels of ``axis`` (0 = clean), for ``compare``.

    Draws are already averaged within a level, so every level weighs the same.
    """
    part = levels[(levels["model"] == model) & (levels["seed"] == seed)]
    chosen = part[
        ((part["axis"] == axis) & part["level"].isin([w for w in which if w > 0]))
        | ((part["axis"] == "clean") & (0 in which))
    ]
    counts = chosen.groupby(["repeat", "half", "enroll_k"]).size()
    if len(counts) != 20 or (counts != len(which)).any():  # 10 folds x 2 k, every level once
        raise RuntimeError(f"{model} seed {seed}: some level is missing on some fold.")
    out = chosen.groupby(["repeat", "half", "enroll_k"], as_index=False)[
        ["auc", "eer", "fnr@tnr0.99"]
    ].mean()
    return out.assign(view=POOLED)


def curve_table(levels: pd.DataFrame) -> list[str]:
    """Markdown rows: per model, axis and level, AUC and change from clean (means over seeds)."""
    lines = [
        "| model | axis | level | AUC k = 10 | AUC k = 200 | AUC mean over k | change from clean |"
        " folds worse | seeds worse |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    per_fold = levels.groupby(["model", "seed", "repeat", "half", "axis", "level"])["auc"].mean()
    for model in ("baseline", "e1_a", "e1_b", *ARMS, "a3"):
        if model not in levels["model"].unique():
            continue
        part = levels[levels["model"] == model]
        clean_fold = per_fold[model].xs("clean", level="axis").droplevel("level")
        for axis, axis_levels in LEVELS.items():
            for level in (0.0, *axis_levels):
                key_axis = "clean" if level == 0 else axis
                cell = part[(part["axis"] == key_axis) & np.isclose(part["level"], level)]
                at_k = cell.groupby("enroll_k")["auc"].mean()
                fold_level = per_fold[model].xs(key_axis, level="axis")
                fold_level = fold_level[
                    np.isclose(fold_level.index.get_level_values("level"), level)
                ]
                change = fold_level.droplevel("level") - clean_fold  # by seed and fold
                by_fold = change.groupby(level=["repeat", "half"]).mean()
                by_seed = change.groupby(level="seed").mean()
                seeds = (
                    ""
                    if model in ("baseline", "e1_a", "e1_b")
                    else (f"{int((by_seed < 0).sum())}/{len(by_seed)}")
                )
                lines.append(
                    f"| {model} | {axis} | {level:g} | {at_k[10]:.4f} | {at_k[200]:.4f} | "
                    f"{at_k.mean():.4f} | {by_fold.mean():+.4f} | "
                    f"{int((by_fold < 0).sum())}/{len(by_fold)} | {seeds} |"
                )
    return lines


def describe(label: str, r) -> str:
    """One markdown bullet for a deterministic or seeded comparison."""
    per_k = ", ".join(f"k = {k}: {d:+.4f}" for k, d in r.per_k.items())
    guards = ", ".join(f"{m} {v:+.4f}" for m, v in r.guardrail_worsening.items())
    seeds = (
        f", seed pairings positive {r.seeds_positive}/{r.n_seeds}" if hasattr(r, "n_seeds") else ""
    )
    threshold = f", threshold {r.threshold:.4f}" if hasattr(r, "threshold") else ""
    return (
        f"- {label}: **{r.mean_difference:+.4f}**, folds positive {r.folds_positive}/10{seeds}"
        f"{threshold}, **{r.verdict}** ({per_k}; guardrail worsening: {guards})."
    )


def realised(tables) -> list[str]:
    """Realised shares of missing values per p (all development attempts, first draw)."""
    holds_flights = sorted({cols[0] for cols in ENCODER_INTERVALS})
    lines = []
    for axis, level, draw, test_table in tables:
        if axis != "missing" or draw != 0:
            continue
        x = test_table[TIMING_COLUMNS].to_numpy()
        lines.append(
            f"p = {level:g}: encoder inputs {np.isnan(x[:, holds_flights]).mean():.3f}, "
            f"baseline columns {np.isnan(x).mean():.3f}"
        )
    return lines


def main() -> None:
    """Run every model, check the clean results, decide, print and log."""
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    only_fast = "--fast" in sys.argv
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    tables = perturbed_tables(table)
    start = time.perf_counter()
    frames = [deterministic_runs(table, tables, fold_list)]
    print(f"deterministic models: {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    if only_fast:
        return
    ext = TimingScaler.fit(concat_windows([external_windows(n, "train")[0] for n in d7.SOURCES]))
    start = time.perf_counter()
    for model in (*ARMS, "a3"):
        for seed in SEEDS:
            for fold in fold_list:
                gru_run(table, tables, fold, model, seed, ext)
    train_minutes = (time.perf_counter() - start) / 60
    for model in (*ARMS, "a3"):
        for seed in SEEDS:
            for f in fold_list:
                frames.append(pd.read_csv(OUT / f"{model}_seed{seed}_r{f.repeat}h{f.half}.csv"))
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(OUT / "curves.csv", index=False)
    levels = per_level(frame)

    # Decision 1: E1's missing-value rule, p in {0.1, 0.2, 0.3, 0.5}.
    e1_p = LEVELS["missing"]
    e1 = compare_arms(
        decision_frame(levels, "e1_b", -1, "missing", e1_p),
        decision_frame(levels, "e1_a", -1, "missing", e1_p),
    )
    # Decision 2: item 5, all five p.
    item5_p = (0.0, *LEVELS["missing"])
    arm_runs = {
        arm: {s: decision_frame(levels, arm, s, "missing", item5_p) for s in SEEDS} for arm in ARMS
    }
    clean_runs = {arm: {s: decision_frame(levels, arm, s, "missing", (0.0,)) for s in SEEDS}
                  for arm in ARMS}  # fmt: skip
    item5 = {}
    for other in ("no_indicator", "no_masking", "neither"):
        sd = max(seed_sd(arm_runs["default"]), seed_sd(arm_runs[other]))
        item5[other] = (
            compare_seeded(arm_runs["default"], arm_runs[other], sd),
            compare_seeded(clean_runs["default"], clean_runs[other], sd),
        )

    lines = [
        f"## d8 — robustness to missing and noisy test timings, decision 017 "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/d8_robustness.py`. Development CV, 10 folds; test"
        " attempts perturbed, enrolment clean; 3 draws per level, common random numbers; primary"
        " scorer for encoders, pooled. Clean results reproduce the logs (baseline, E1) and the"
        " saved D7 runs exactly (A0 default seeds 100-102, A3 seeds 100-102), else the script"
        f" stops. GRU runs: {len(ARMS) * 30 + 30}, {train_minutes:.0f} min in this call.",
        "- Realised missing shares (first draw): " + "; ".join(realised(tables)) + ".",
        "",
        "Decision 1, E1's missing-value rule (decision 002; mean over k, draws and p in"
        " {0.1, 0.2, 0.3, 0.5}):",
        "",
        describe("E1 (b) conditional mean minus (a) mean fill", e1),
        "",
        "Decision 2, decision 008 item 5 (decision 007's seed rules; mean over k, draws and all"
        " five p; in brackets the same comparison at p = 0, the item's guardrail):",
        "",
    ]
    for other, (result, clean) in item5.items():
        lines.append(describe(f"default minus {other}", result))
        lines.append(f"  - at p = 0: {clean.mean_difference:+.4f} ({clean.folds_positive}/10)")
    lines += ["", "Curves (pooled AUC; change from the model's own clean value, folds mean):", ""]
    lines += curve_table(levels)
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
