"""D7: decision 007's runs as decision 012 carries them out (A0 against A3, development folds only).

1. A3 pre-training (Aalto + CA-159 train users, one source per batch in proportion to windows;
   Aalto K = 4, P = 32; CA-159 K = 3, P = 42; 5,000 steps, lr 0.001; one scaler fitted on both
   sources' train windows) for seeds 0, 1, 2 (grid) and 100, 101, 102 (final).
2. Sanity gate for every pre-training, on Aalto and CA-159 (margin >= 0.05 over the same seed's
   untrained weights, same scaler). If any seed fails, the script stops before any CMU number.
3. A3's own grid on the inner split (decision 010's 4 configurations and choice rule), fine-tuned
   from pre-training seeds 0, 1, 2 (fine-tuning seed = pre-training seed).
4. Final runs on the 10 dev folds with fresh seeds: A0 100-104 (500 steps, lr 0.0003, per-fold
   CMU scaler); A3 100-102 with its chosen configuration (external scaler); A3 zero-shot (no
   fine-tuning, descriptive).
5. Decision: A3 - A0 under decision 007's seed rules (``compare_seeded``; sd_seed the larger of
   the two arms'). Reported against the baseline, the by-type no-learning row and E1, recomputed
   here per fold; a deterministic reference is paired with every seed of the candidate.

Runs are saved one by one under ``outputs/d7/`` (not committed) so an interrupted run resumes.
Evaluation subjects are never loaded. Appended to ``docs/experiments.md``.
"""

import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_by_type import by_type  # noqa: E402
from dev_baseline import LOG, commit_id  # noqa: E402
from pilot import gate_set  # noqa: E402
from transform_ablation import features  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, run_fold, score_fold, training_rows  # noqa: E402
from keystroke.eval.gate import AALTO_GATE_USERS, gate_auc, gate_users  # noqa: E402
from keystroke.eval.inner import INNER_PATH, load_inner, tuning_fold  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.eval.tuning import Config, choose  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.inputs import Standardiser  # noqa: E402
from keystroke.models.linear import fit_wccn  # noqa: E402
from keystroke.models.pretrain import PRETRAIN_LR, from_pretrained, pretrain_mixed  # noqa: E402
from keystroke.models.tensors import TimingScaler, encoder_arrays, windows_from_cmu_rows  # noqa: E402
from keystroke.models.train import TrainConfig, embed  # noqa: E402
from keystroke.models.windows import cmu_windows, concat_windows, external_windows  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402

PRETRAIN_STEPS = 5_000  # decision 011
SOURCES = {"aalto": (32, 4), "ca159": (42, 3)}  # (P, K), decision 009
GATE_MARGIN = 0.05
NEAR = 0.002  # decision 002
GRID = [Config(steps, lr) for steps in (500, 2000) for lr in (1e-3, 3e-4)]
GRID_SEEDS = (0, 1, 2)
A0_SEEDS = (100, 101, 102, 103, 104)
A3_SEEDS = (100, 101, 102)
A0_CONFIG = Config(500, 3e-4)  # decision 010
P, K = 12, 4
OUT = Path("outputs") / "d7"


def pretrained(seed: int, sources, scaler, gates) -> dict:
    """Pre-train (or load) A3 for ``seed``; return its state and gate results."""
    weights, record = OUT / f"a3_seed{seed}.pt", OUT / f"a3_seed{seed}_gate.json"
    if not weights.exists():
        start = time.perf_counter()
        encoder, losses = pretrain_mixed(sources, scaler, PRETRAIN_STEPS, seed)
        seconds = time.perf_counter() - start
        result = {"seconds": seconds, "final_loss": float(np.mean(losses[-500:]))}
        for name, arrays, trials in gates:
            result[f"{name}_random"] = gate_auc(embed(GRUEncoder(seed), arrays), trials)
            result[f"{name}_trained"] = gate_auc(embed(encoder, arrays), trials)
        torch.save(encoder.state_dict(), weights)
        record.write_text(json.dumps(result, indent=1))
        print(f"pre-trained seed {seed}: {result}", flush=True)
    return {"state": torch.load(weights), **json.loads(record.read_text())}


def saved_run(path: Path, compute) -> pd.DataFrame:
    """Return the run stored at ``path``, computing and saving it first if needed."""
    if not path.exists():
        start = time.perf_counter()
        metrics, retrieval, losses = compute()
        metrics.assign(
            map_at_r=retrieval,
            final_loss=float(np.mean(losses[-50:])) if losses else np.nan,
            seconds=time.perf_counter() - start,
        ).to_csv(path, index=False)
        print(f"done {path.name}", flush=True)
    return pd.read_csv(path)


def fine_tune(table, fold, factory, config: Config, seed: int, scaler=None):
    """Return a ``saved_run`` computation: train on ``fold.train``, score ``fold.val``."""

    def compute():
        result = run_fold(
            table, fold, factory, TrainConfig(config.steps, config.lr, P, K, seed), scaler
        )
        return result.metrics, result.map_at_r, result.losses

    return compute


def zero_shot(table, fold, state, scaler):
    """Return a ``saved_run`` computation: the pre-trained encoder scored without fine-tuning."""

    def compute():
        training_rows(table, fold)  # same leakage check as every other arm
        encoder = from_pretrained(state)(0)
        _, metrics, retrieval = score_fold(
            table,
            fold,
            lambda rows: embed(encoder, encoder_arrays(windows_from_cmu_rows(rows), scaler)),
        )
        return metrics, retrieval, []

    return compute


def references(table, fold_list) -> dict[str, pd.DataFrame]:
    """Baseline, by-type no-learning row and E1 (WCCN) per fold, as their scripts compute them."""
    rows = {"baseline": [], "by-type row": [], "E1 (WCCN)": []}
    for fold in fold_list:
        train = training_rows(table, fold)
        tag = {"repeat": fold.repeat, "half": fold.half}
        base, _ = score_group(table, fold.val, ScaledManhattan.fit)
        rows["baseline"].append(evaluate(base).assign(**tag))
        x_train = features(train[TIMING_COLUMNS].to_numpy(), log=False)
        position = Standardiser.fit(x_train)
        wccn = fit_wccn(position.apply(x_train), train["subject"].to_numpy())
        transforms = {
            "by-type row": by_type(TimingScaler.fit(cmu_windows(train))),
            "E1 (WCCN)": lambda r, s=position, e=wccn: e.apply(s.apply(features(r, log=False))),
        }
        for name, transform in transforms.items():
            _, metrics, _ = score_fold(table, fold, transform)
            rows[name].append(metrics[metrics["scorer"] == PRIMARY].assign(**tag))
    return {name: pd.concat(parts, ignore_index=True) for name, parts in rows.items()}


def by_seed(frame: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Split one arm's primary-scorer rows by seed."""
    primary = frame[frame["scorer"] == PRIMARY]
    return {int(s): g for s, g in primary.groupby("seed")}


def pooled_k(runs: dict[int, pd.DataFrame], k: int, metric: str = "auc") -> float:
    """Pooled ``metric`` at enrolment size ``k``, mean over folds and seeds."""
    return float(
        np.mean(
            [r[(r["view"] == POOLED) & (r["enroll_k"] == k)][metric].mean() for r in runs.values()]
        )
    )


def describe(label: str, r) -> str:
    """One log line for a ``SeededComparison``."""
    guards = ", ".join(f"{m} {v:+.4f}" for m, v in r.guardrail_worsening.items())
    return (
        f"- {label}: **{r.mean_difference:+.4f}** (threshold {r.threshold:.4f}), folds positive "
        f"{r.folds_positive}/10, seed pairings positive {r.seeds_positive}/{r.n_seeds}, "
        f"**{r.verdict}** (k = 10: {r.per_k[10]:+.4f}, k = 200: {r.per_k[200]:+.4f}; guardrail "
        f"worsening: {guards})."
    )


def near_threshold(r) -> str:
    """Decision 002 / 007: flag a difference within 0.002 of its threshold (A/A rerun first)."""
    if abs(r.mean_difference - r.threshold) <= NEAR:
        return "- **Within ±0.002 of the threshold: the A/A test must be rerun before the call.**"
    return (
        f"- Distance from the threshold: {r.mean_difference - r.threshold:+.4f} (more than ±0.002; "
        "no A/A rerun needed)."
    )


def main() -> None:
    """Pre-train, gate, tune, run, compare, print and log."""
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    train = {name: external_windows(name, "train") for name in SOURCES}
    scaler = TimingScaler.fit(concat_windows([w for w, _ in train.values()]))
    sources = [(name, train[name][0], p, k) for name, (p, k) in SOURCES.items()]
    aalto_val, _ = external_windows("aalto", "val")
    ca159_val, _ = external_windows("ca159", "val")
    gate_sets = {
        "aalto": gate_set(aalto_val, gate_users(aalto_val, AALTO_GATE_USERS)),
        "ca159": gate_set(ca159_val, sorted(set(ca159_val.subject))),
    }
    gates = [(n, encoder_arrays(w, scaler), trials) for n, (w, trials) in gate_sets.items()]
    pre = {s: pretrained(s, sources, scaler, gates) for s in (*GRID_SEEDS, *A3_SEEDS)}
    sizes = {name: len(w) for name, (w, _) in train.items()}
    share = sizes["ca159"] / sum(sizes.values())
    lines = [
        f"## d7 — decision 007's runs, as decision 012 carries them out ({date.today()}, "
        f"commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/d7_runs.py`. Development folds only.",
        f"- A3 pre-training: Aalto {train['aalto'][1]}; CA-159 {train['ca159'][1]}. CA-159 batch "
        f"share {100 * share:.2f}%. {PRETRAIN_STEPS:,} steps, lr {PRETRAIN_LR:g}. Scaler (Aalto + "
        f"CA-159 train windows): {scaler}.",
        "",
        "| A3 seed | Aalto gate random → trained | CA-159 gate random → trained | pass | "
        "loss (last 500) | min |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    failed = []
    for seed, r in pre.items():
        margins = [r[f"{n}_trained"] - r[f"{n}_random"] for n in gate_sets]
        ok = all(m >= GATE_MARGIN for m in margins)
        if not ok:
            failed.append(seed)
        lines.append(
            f"| {seed} | {r['aalto_random']:.4f} → {r['aalto_trained']:.4f} | "
            f"{r['ca159_random']:.4f} → {r['ca159_trained']:.4f} | {'yes' if ok else '**no**'} | "
            f"{r['final_loss']:.3f} | {r['seconds'] / 60:.1f} |"
        )
    if failed:
        lines += ["", f"- **Gate failed for seeds {failed}: stopped before any CMU number.**"]
        entry = "\n".join(lines) + "\n"
        print(entry)
        with LOG.open("a") as handle:
            handle.write("\n" + entry)
        raise SystemExit(1)

    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    inner = load_inner(INNER_PATH, tuning_fold(fold_list))
    grid_scores, grid_rows = {c: [] for c in GRID}, []
    for config in GRID:
        for seed in GRID_SEEDS:
            path = OUT / f"grid_a3_s{config.steps}_lr{config.lr:g}_seed{seed}.csv"
            factory = from_pretrained(pre[seed]["state"])
            run = saved_run(path, fine_tune(table, inner, factory, config, seed, scaler))
            pooled = run[(run["scorer"] == PRIMARY) & (run["view"] == POOLED)]
            grid_scores[config].append(float(pooled["auc"].mean()))
    chosen = choose(grid_scores)
    for config in GRID:
        values = grid_scores[config]
        grid_rows.append(
            f"| {config.steps} | {config.lr:g} | {', '.join(f'{v:.4f}' for v in values)} | "
            f"{np.mean(values):.4f} | {np.std(values, ddof=1):.4f} |"
        )

    runs = {"A0": [], "A3": [], "A3 zero-shot": []}
    for fold in fold_list:
        tag = f"r{fold.repeat}h{fold.half}"
        meta = {"repeat": fold.repeat, "half": fold.half}
        for seed in A0_SEEDS:
            compute = fine_tune(table, fold, GRUEncoder, A0_CONFIG, seed)
            runs["A0"].append(
                saved_run(OUT / f"a0_seed{seed}_{tag}.csv", compute).assign(seed=seed, **meta)
            )
        for seed in A3_SEEDS:
            state = pre[seed]["state"]
            compute = fine_tune(table, fold, from_pretrained(state), chosen, seed, scaler)
            runs["A3"].append(
                saved_run(OUT / f"a3_seed{seed}_{tag}.csv", compute).assign(seed=seed, **meta)
            )
            compute = zero_shot(table, fold, state, scaler)
            runs["A3 zero-shot"].append(
                saved_run(OUT / f"a3zs_seed{seed}_{tag}.csv", compute).assign(seed=seed, **meta)
            )
    arms = {name: by_seed(pd.concat(parts, ignore_index=True)) for name, parts in runs.items()}
    refs = references(table, fold_list)
    sds = {name: seed_sd(r) for name, r in arms.items()}
    sd = max(sds["A0"], sds["A3"])

    lines += [
        "",
        f"A3 grid on the inner split (fine-tuned from pre-training seeds {list(GRID_SEEDS)}; "
        "pooled AUC mean over k on the 5 inner-validation subjects; not comparable with 10-fold "
        "numbers):",
        "",
        "| steps | lr | per seed | seed mean | seed sd |",
        "| --- | --- | --- | --- | --- |",
        *grid_rows,
        "",
        f"- **A3's configuration (decision 010 rule): steps {chosen.steps}, lr {chosen.lr:g}.** "
        f"A0's: steps {A0_CONFIG.steps}, lr {A0_CONFIG.lr:g} (decision 010).",
        "",
        "Final runs, 10 dev folds, primary scorer, pooled (seed mean; seed sd of the mean over k):",
        "",
        "| arm | seeds | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 |"
        " MAP@R |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in arms.items():
        frame = pd.concat(r.values())
        pooled = frame[frame["view"] == POOLED]
        seed_means = pooled.groupby("seed")["auc"].mean()
        one = frame.groupby(["seed", "repeat", "half"]).first()
        lines.append(
            f"| {name} | {sorted(r)} | {pooled_k(r, 10):.4f} | {pooled_k(r, 200):.4f} | "
            f"{seed_means.mean():.4f} ({seed_means.std(ddof=1):.4f}) | "
            f"{pooled['eer'].mean():.4f} | {pooled['fnr@tnr0.99'].mean():.4f} | "
            f"{one['map_at_r'].mean():.4f} |"
        )
    for name, frame in refs.items():
        pooled = frame[frame["view"] == POOLED]
        one = {0: frame}
        lines.append(
            f"| {name} | — | {pooled_k(one, 10):.4f} | {pooled_k(one, 200):.4f} | "
            f"{pooled['auc'].mean():.4f} | {pooled['eer'].mean():.4f} | "
            f"{pooled['fnr@tnr0.99'].mean():.4f} | — |"
        )
    decision = compare_seeded(arms["A3"], arms["A0"], sd)
    lines += [
        "",
        f"- sd_seed: A0 {sds['A0']:.4f} (5 seeds), A3 {sds['A3']:.4f} (3 seeds), zero-shot "
        f"{sds['A3 zero-shot']:.4f}; decision sd_seed = {sd:.4f}.",
        "- **Decision (decision 007, read by decision 012):**",
        describe("A3 minus A0", decision),
        near_threshold(decision),
        "- Descriptive: zero-shot A3 against A0 (decision sd_seed) and both arms against the "
        "references (a deterministic reference is paired with every seed of the candidate; "
        "sd_seed is the candidate's own):",
        describe("A3 zero-shot minus A0", compare_seeded(arms["A3 zero-shot"], arms["A0"], sd)),
    ]
    for arm in ("A0", "A3"):
        for ref, frame in refs.items():
            reference = dict.fromkeys(arms[arm], frame)
            lines.append(
                describe(f"{arm} minus {ref}", compare_seeded(arms[arm], reference, sds[arm]))
            )
    minutes = sum(run["seconds"].iloc[0] for parts in runs.values() for run in parts)
    lines.append(f"- Fine-tuning and scoring wall-clock (final runs): {minutes / 60:.0f} min.")
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
