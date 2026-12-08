"""Decision 007's shuffled-label control, as decision 013 fixes it (development folds only).

The A3 recipe with the person labels of Aalto sentences and CA-159 sessions shuffled
(``shuffle_persons``, one permutation per source): same sources, proportions, P and K, steps,
learning rate and scaler as A3, then A3's fine-tuning configuration (2,000 steps, lr 0.001) on the
10 dev folds, seeds 100-102 paired with A3's. The gate is reported, not a stop rule. Compared
with A0 (P10) and A3 (P22) under decision 007's seed rules, with per-fold paired subject-bootstrap
intervals against the scores ``d7_intervals.py`` kept. Zero-shot is scored (descriptive). Runs
and scores go to ``outputs/d7/`` (not committed). Appended to ``docs/experiments.md``.
"""

import json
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

import d7_intervals as di  # noqa: E402
import d7_runs as d7  # noqa: E402
from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.compare import POOLED, compare_seeded, seed_sd  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, run_fold, score_fold, training_rows  # noqa: E402
from keystroke.eval.gate import AALTO_GATE_USERS, gate_auc, gate_users  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.pretrain import from_pretrained, pretrain_mixed  # noqa: E402
from keystroke.models.tensors import TimingScaler, encoder_arrays, windows_from_cmu_rows  # noqa: E402
from keystroke.models.train import TrainConfig, embed  # noqa: E402
from keystroke.models.windows import concat_windows, external_windows, shuffle_persons  # noqa: E402

ARM = "shuf"


def shuffled_sources(train: dict, seed: int) -> list:
    """Return the A3 sources, each with person labels permuted by its own stream of ``seed``."""
    streams = np.random.SeedSequence(seed).generate_state(len(d7.SOURCES))
    return [
        (name, shuffle_persons(train[name], int(stream)), p, k)
        for (name, (p, k)), stream in zip(d7.SOURCES.items(), streams, strict=True)
    ]


def pretrained(seed: int, train: dict, scaler, gates) -> dict:
    """Pre-train (or load) the shuffled control for ``seed``; return its state and gate."""
    weights, record = d7.OUT / f"{ARM}_seed{seed}.pt", d7.OUT / f"{ARM}_seed{seed}_gate.json"
    if not weights.exists():
        start = time.perf_counter()
        sources = shuffled_sources(train, seed)
        encoder, losses = pretrain_mixed(sources, scaler, d7.PRETRAIN_STEPS, seed)
        result = {
            "seconds": time.perf_counter() - start,
            "final_loss": float(np.mean(losses[-500:])),
        }
        for name, arrays, trials in gates:
            result[f"{name}_random"] = gate_auc(embed(GRUEncoder(seed), arrays), trials)
            result[f"{name}_trained"] = gate_auc(embed(encoder, arrays), trials)
        torch.save(encoder.state_dict(), weights)
        record.write_text(json.dumps(result, indent=1))
        print(f"pre-trained {ARM} seed {seed}: {result}", flush=True)
    return {"state": torch.load(weights), **json.loads(record.read_text())}


def run(table, fold, state, scaler, seed: int, fine_tune: bool) -> pd.DataFrame:
    """Fine-tune (or only score) one fold; keep metrics and the primary scores."""
    arm = ARM if fine_tune else f"{ARM}zs"
    tag = f"r{fold.repeat}h{fold.half}"
    path, scores = d7.OUT / f"{arm}_seed{seed}_{tag}.csv", di.score_path(arm, seed, tag)
    if not path.exists():
        start = time.perf_counter()
        if fine_tune:
            config = TrainConfig(di.A3_CONFIG.steps, di.A3_CONFIG.lr, d7.P, d7.K, seed)
            result = run_fold(table, fold, from_pretrained(state), config, scaler)
            all_scores, metrics, retrieval = result.scores, result.metrics, result.map_at_r
            loss = float(np.mean(result.losses[-50:]))
        else:
            training_rows(table, fold)
            encoder = from_pretrained(state)(0)
            all_scores, metrics, retrieval = score_fold(
                table,
                fold,
                lambda r: embed(encoder, encoder_arrays(windows_from_cmu_rows(r), scaler)),
            )
            loss = np.nan
        all_scores[PRIMARY].to_parquet(scores)
        metrics.assign(
            map_at_r=retrieval, final_loss=loss, seconds=time.perf_counter() - start
        ).to_csv(path, index=False)
        print(f"done {path.name}", flush=True)
    frame = pd.read_csv(path).assign(seed=seed, repeat=fold.repeat, half=fold.half)
    return frame[frame["scorer"] == PRIMARY]


def main() -> None:
    """Pre-train, run, compare, bootstrap, print and log."""
    torch.set_num_threads(4)
    train = {name: external_windows(name, "train")[0] for name in d7.SOURCES}
    scaler = TimingScaler.fit(concat_windows(list(train.values())))
    aalto_val, _ = external_windows("aalto", "val")
    ca159_val, _ = external_windows("ca159", "val")
    gate_sets = {
        "aalto": d7.gate_set(aalto_val, gate_users(aalto_val, AALTO_GATE_USERS)),
        "ca159": d7.gate_set(ca159_val, sorted(set(ca159_val.subject))),
    }
    gates = [(n, encoder_arrays(w, scaler), trials) for n, (w, trials) in gate_sets.items()]
    pre = {s: pretrained(s, train, scaler, gates) for s in d7.A3_SEEDS}

    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    parts = {"shuffled": [], "shuffled zero-shot": []}
    for fold in fold_list:
        for seed in d7.A3_SEEDS:
            parts["shuffled"].append(run(table, fold, pre[seed]["state"], scaler, seed, True))
            parts["shuffled zero-shot"].append(
                run(table, fold, pre[seed]["state"], scaler, seed, False)
            )
    arms = {name: d7.by_seed(pd.concat(p, ignore_index=True)) for name, p in parts.items()}
    arms["A0"] = di.saved_arm("a0", d7.A0_SEEDS, fold_list)
    arms["A3"] = di.saved_arm("a3", d7.A3_SEEDS, fold_list)
    sds = {name: seed_sd(r) for name, r in arms.items()}

    comparisons = [
        ("shuffled − A0", "shuffled", "A0", ARM, "a0"),
        ("A3 − shuffled", "A3", "shuffled", "a3", ARM),
        ("shuffled zero-shot − A0", "shuffled zero-shot", "A0", f"{ARM}zs", "a0"),
    ]
    tasks = [
        (label, other, base, seed, number, f"r{f.repeat}h{f.half}")
        for label, _, _, other, base in comparisons
        for seed in d7.A3_SEEDS
        for number, f in enumerate(fold_list)
    ]
    with get_context("spawn").Pool(4) as pool:  # no fork after torch threads
        ci = pd.concat(pool.map(di.interval, tasks), ignore_index=True)
    ci.to_csv(d7.OUT / "intervals_shuffled.csv", index=False)

    lines = [
        f"## d7-shuffled — decision 007's shuffled-label control, as decision 013 fixes it "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/d7_shuffled.py`. A3's recipe with person labels "
        "permuted across Aalto sentences and CA-159 sessions; seeds 100-102 paired with A3's; "
        f"fine-tuning {di.A3_CONFIG.steps} steps, lr {di.A3_CONFIG.lr:g}. Development folds only.",
        "",
        "| seed | Aalto gate random → trained | CA-159 gate random → trained | margin ≥ 0.05 | "
        "loss (last 500) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for seed, r in pre.items():
        ok = all(r[f"{n}_trained"] - r[f"{n}_random"] >= d7.GATE_MARGIN for n in gate_sets)
        lines.append(
            f"| {seed} | {r['aalto_random']:.4f} → {r['aalto_trained']:.4f} | "
            f"{r['ca159_random']:.4f} → {r['ca159_trained']:.4f} | {'yes' if ok else 'no'} | "
            f"{r['final_loss']:.3f} |"
        )
    lines += [
        "",
        "| arm | seeds | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | "
        "MAP@R |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in arms.items():
        frame = pd.concat(r.values())
        pooled = frame[frame["view"] == POOLED]
        seed_means = pooled.groupby("seed")["auc"].mean()
        one = frame.groupby(["seed", "repeat", "half"]).first()
        lines.append(
            f"| {name} | {sorted(r)} | {d7.pooled_k(r, 10):.4f} | {d7.pooled_k(r, 200):.4f} | "
            f"{seed_means.mean():.4f} ({seed_means.std(ddof=1):.4f}) | "
            f"{pooled['eer'].mean():.4f} | {pooled['fnr@tnr0.99'].mean():.4f} | "
            f"{one['map_at_r'].mean():.4f} |"
        )
    lines += ["", f"- sd_seed: {', '.join(f'{n} {v:.4f}' for n, v in sds.items())}."]
    for label, cand, ref, _, _ in comparisons:
        result = compare_seeded(arms[cand], arms[ref], max(sds[cand], sds[ref]))
        lines += [d7.describe(label, result), d7.near_threshold(result)]
    lines += [
        "",
        "| comparison | enroll_k | metric | mean difference | mean per-fold interval | "
        "intervals above 0 | intervals below 0 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, *_ in comparisons:
        part = ci[(ci["comparison"] == label) & ci["metric"].isin(di.METRICS)]
        for (k, metric), g in part.groupby(["enroll_k", "metric"], sort=True):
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
