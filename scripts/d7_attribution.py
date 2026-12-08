"""Decision 007's attribution arms (A1, A2) and dose-response, as decision 014 fixes them.

1. A1 (Aalto train users) and A2 (CA-159 train users): A3's recipe with one source, each with
   its own scaler. Pre-training seeds 0-2 (grid) and 100-102 (final). The gate stops an arm on
   its own source only (margin >= 0.05 over random weights); the other source is reported.
2. Each arm's own grid on the inner split (decision 010's configurations and choice rule).
3. Dose points: Aalto pre-training on 124 and 1,000 users (nested, one seeded draw), with A1's
   scaler, steps and chosen fine-tuning configuration; A1 is the "all users" point.
4. Final runs on the 10 dev folds, seeds 100-102, fine-tuned and zero-shot; primary scores kept.
5. Comparisons under decision 007's seed rules, with per-fold paired subject-bootstrap intervals.

Runs, weights and scores go to ``outputs/d7/`` (not committed); an interrupted call resumes.
Evaluation subjects are never loaded. Appended to ``docs/experiments.md``.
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
from keystroke.eval.inner import INNER_PATH, load_inner, tuning_fold  # noqa: E402
from keystroke.eval.tuning import Config, choose  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.pretrain import from_pretrained, pretrain_mixed  # noqa: E402
from keystroke.models.tensors import TimingScaler, encoder_arrays, windows_from_cmu_rows  # noqa: E402
from keystroke.models.train import TrainConfig, embed  # noqa: E402
from keystroke.models.windows import external_windows, keep_users  # noqa: E402

ARMS = {"a1": "aalto", "a2": "ca159"}  # arm -> its one source (decision 014, reading 1)
DOSE = {"a1u124": 124, "a1u1000": 1000}  # Aalto users per dose point (reading 6)
DOSE_SEED = 7
NAMES = {"a1": "A1", "a2": "A2", "a1u124": "Aalto-124", "a1u1000": "Aalto-1000"}


def pretrained(arm: str, seed: int, source: str, windows, scaler, gates) -> dict:
    """Pre-train (or load) one single-source arm for ``seed``; return its state and gate."""
    weights, record = d7.OUT / f"{arm}_seed{seed}.pt", d7.OUT / f"{arm}_seed{seed}_gate.json"
    if not weights.exists():
        p, k = d7.SOURCES[source]
        start = time.perf_counter()
        encoder, losses = pretrain_mixed([(source, windows, p, k)], scaler, d7.PRETRAIN_STEPS, seed)
        result = {
            "seconds": time.perf_counter() - start,
            "final_loss": float(np.mean(losses[-500:])),
        }
        for name, arrays, trials in gates:
            result[f"{name}_random"] = gate_auc(embed(GRUEncoder(seed), arrays), trials)
            result[f"{name}_trained"] = gate_auc(embed(encoder, arrays), trials)
        torch.save(encoder.state_dict(), weights)
        record.write_text(json.dumps(result, indent=1))
        print(f"pre-trained {arm} seed {seed}: {result}", flush=True)
    return {"state": torch.load(weights), **json.loads(record.read_text())}


def margin(record: dict, source: str) -> float:
    """Gate margin of one pre-training on one source."""
    return record[f"{source}_trained"] - record[f"{source}_random"]


def run(table, fold, arm: str, seed: int, state, scaler, config: Config | None) -> pd.DataFrame:
    """Fine-tune with ``config`` (or only score, if None) one fold; keep metrics and scores."""
    name = arm if config is not None else f"{arm}zs"
    tag = f"r{fold.repeat}h{fold.half}"
    path, scores = d7.OUT / f"{name}_seed{seed}_{tag}.csv", di.score_path(name, seed, tag)
    if not path.exists():
        start = time.perf_counter()
        if config is not None:
            train = TrainConfig(config.steps, config.lr, d7.P, d7.K, seed)
            result = run_fold(table, fold, from_pretrained(state), train, scaler)
            all_scores, metrics, retrieval = result.scores, result.metrics, result.map_at_r
            loss = float(np.mean(result.losses[-50:]))
        else:
            training_rows(table, fold)  # same leakage check as every other arm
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


def grid(table, inner, arm: str, pre: dict, scaler) -> tuple[Config, list[str]]:
    """Run one arm's grid on the inner split; return its choice and the log rows."""
    scores = {c: [] for c in d7.GRID}
    for config in d7.GRID:
        for seed in d7.GRID_SEEDS:
            path = d7.OUT / f"grid_{arm}_s{config.steps}_lr{config.lr:g}_seed{seed}.csv"
            factory = from_pretrained(pre[seed]["state"])
            result = d7.saved_run(path, d7.fine_tune(table, inner, factory, config, seed, scaler))
            pooled = result[(result["scorer"] == PRIMARY) & (result["view"] == POOLED)]
            scores[config].append(float(pooled["auc"].mean()))
    rows = [
        f"| {NAMES[arm]} | {c.steps} | {c.lr:g} | {', '.join(f'{v:.4f}' for v in scores[c])} | "
        f"{np.mean(scores[c]):.4f} | {np.std(scores[c], ddof=1):.4f} |"
        for c in d7.GRID
    ]
    return choose(scores), rows


def arm_row(name: str, runs: dict) -> str:
    """One row of the final table."""
    frame = pd.concat(runs.values())
    pooled = frame[frame["view"] == POOLED]
    seed_means = pooled.groupby("seed")["auc"].mean()
    one = frame.groupby(["seed", "repeat", "half"]).first()
    return (
        f"| {name} | {sorted(runs)} | {d7.pooled_k(runs, 10):.4f} | {d7.pooled_k(runs, 200):.4f} | "
        f"{seed_means.mean():.4f} ({seed_means.std(ddof=1):.4f}) | {pooled['eer'].mean():.4f} | "
        f"{pooled['fnr@tnr0.99'].mean():.4f} | {one['map_at_r'].mean():.4f} |"
    )


def main() -> None:
    """Pre-train, gate, tune, run, compare, bootstrap, print and log."""
    torch.set_num_threads(4)
    d7.OUT.mkdir(parents=True, exist_ok=True)
    train = {source: external_windows(source, "train")[0] for source in ARMS.values()}
    scalers = {source: TimingScaler.fit(w) for source, w in train.items()}
    aalto_val, _ = external_windows("aalto", "val")
    ca159_val, _ = external_windows("ca159", "val")
    gate_sets = {
        "aalto": d7.gate_set(aalto_val, gate_users(aalto_val, AALTO_GATE_USERS)),
        "ca159": d7.gate_set(ca159_val, sorted(set(ca159_val.subject))),
    }

    def gates(scaler):
        return [(n, encoder_arrays(w, scaler), trials) for n, (w, trials) in gate_sets.items()]

    dose_users = {arm: gate_users(train["aalto"], n, seed=DOSE_SEED) for arm, n in DOSE.items()}
    windows = {"a1": train["aalto"], "a2": train["ca159"]}
    windows |= {arm: keep_users(train["aalto"], users) for arm, users in dose_users.items()}
    scaler_of = {"a1": scalers["aalto"], "a2": scalers["ca159"]} | dict.fromkeys(
        DOSE, scalers["aalto"]
    )
    own = {"a1": "aalto", "a2": "ca159"} | dict.fromkeys(DOSE, "aalto")

    pre: dict[str, dict[int, dict]] = {}
    for arm in (*ARMS, *DOSE):
        seeds = (*d7.GRID_SEEDS, *d7.A3_SEEDS) if arm in ARMS else d7.A3_SEEDS
        g = gates(scaler_of[arm])
        pre[arm] = {s: pretrained(arm, s, own[arm], windows[arm], scaler_of[arm], g) for s in seeds}
    passed = {
        arm: all(margin(r, own[arm]) >= d7.GATE_MARGIN for r in records.values())
        for arm, records in pre.items()
    }

    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    inner = load_inner(INNER_PATH, tuning_fold(fold_list))
    chosen, grid_rows = {}, []
    for arm in ARMS:
        if passed[arm]:
            chosen[arm], rows = grid(table, inner, arm, pre[arm], scaler_of[arm])
            grid_rows += rows
    if "a1" in chosen:
        chosen |= dict.fromkeys((a for a in DOSE if passed[a]), chosen["a1"])

    parts: dict[str, list] = {}
    for fold in fold_list:
        for arm, config in chosen.items():
            for seed in d7.A3_SEEDS:
                state, scaler = pre[arm][seed]["state"], scaler_of[arm]
                parts.setdefault(arm, []).append(run(table, fold, arm, seed, state, scaler, config))
                parts.setdefault(f"{arm}zs", []).append(
                    run(table, fold, arm, seed, state, scaler, None)
                )
    arms = {key: d7.by_seed(pd.concat(p, ignore_index=True)) for key, p in parts.items()}
    arms["a0"] = di.saved_arm("a0", d7.A0_SEEDS, fold_list)
    arms["a3"] = di.saved_arm("a3", d7.A3_SEEDS, fold_list)
    sds = {key: seed_sd(r) for key, r in arms.items()}
    label = NAMES | {"a0": "A0", "a3": "A3"} | {f"{a}zs": f"{NAMES[a]} zero-shot" for a in NAMES}

    wanted = [
        ("a1", "a0", "decision 014, P24"),
        ("a2", "a0", "P25"),
        ("a3", "a1", "P24"),
        ("a3", "a2", "what Aalto adds to CA-159"),
        ("a1", "a1u1000", "dose: all − 1,000, P27"),
        ("a1u1000", "a1u124", "dose: 1,000 − 124"),
        ("a2", "a1u124", "P11: A2 − Aalto-124"),
    ]
    comparisons = [(c, r, why) for c, r, why in wanted if c in arms and r in arms]
    interval_pairs = [(c, r) for c, r, _ in comparisons]
    interval_pairs += [(a, "baseline") for a in ("a1", "a2") if a in arms]
    tasks = [
        (f"{label[c]} − {label.get(r, r)}", c, r, seed, number, f"r{f.repeat}h{f.half}")
        for c, r in interval_pairs
        for seed in d7.A3_SEEDS
        for number, f in enumerate(fold_list)
    ]
    with get_context("spawn").Pool(4) as pool:  # no fork after torch threads
        ci = pd.concat(pool.map(di.interval, tasks), ignore_index=True)
    ci.to_csv(d7.OUT / "intervals_attribution.csv", index=False)

    lines = [
        f"## d7-attribution — decision 007's A1, A2 and dose-response, as decision 014 fixes them "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/d7_attribution.py`. Development folds only. "
        f"Dose users: one draw (seed {DOSE_SEED}) over the sorted Aalto train users; the 124 are "
        f"inside the 1,000: {set(dose_users['a1u124']) <= set(dose_users['a1u1000'])}.",
        "- Pre-training windows: "
        + ", ".join(
            f"{NAMES[a]} {len(w):,} ({len(set(w.subject))} users)" for a, w in windows.items()
        )
        + f". {d7.PRETRAIN_STEPS:,} steps each.",
        "",
        "| arm | seed | Aalto gate random → trained | CA-159 gate random → trained | own source | "
        "own margin ≥ 0.05 | loss (last 500) | min |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, records in pre.items():
        for seed, r in records.items():
            ok = margin(r, own[arm]) >= d7.GATE_MARGIN
            lines.append(
                f"| {NAMES[arm]} | {seed} | {r['aalto_random']:.4f} → {r['aalto_trained']:.4f} | "
                f"{r['ca159_random']:.4f} → {r['ca159_trained']:.4f} | {own[arm]} | "
                f"{'yes' if ok else '**no**'} | {r['final_loss']:.3f} | {r['seconds'] / 60:.1f} |"
            )
    untested = [NAMES[a] for a, ok in passed.items() if not ok]
    if untested:
        lines += ["", f"- **Gate failed on the own source: {untested} untested (decision 007).**"]
    lines += [
        "",
        "Grids on the inner split (pooled AUC mean over k on the 5 inner-validation subjects; not "
        "comparable with 10-fold numbers):",
        "",
        "| arm | steps | lr | per seed | seed mean | seed sd |",
        "| --- | --- | --- | --- | --- | --- |",
        *grid_rows,
        "",
        "- Chosen (decision 010 rule): "
        + "; ".join(f"{NAMES[a]} {c.steps} steps, lr {c.lr:g}" for a, c in chosen.items())
        + " (dose points take A1's).",
        "",
        "| arm | seeds | AUC k=10 | AUC k=200 | AUC mean over k (seed sd) | EER | FNR@TNR99 | "
        "MAP@R |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *(arm_row(label[key], r) for key, r in arms.items()),
        "",
        f"- sd_seed: {', '.join(f'{label[k]} {v:.4f}' for k, v in sds.items())}.",
    ]
    for cand, ref, why in comparisons:
        result = compare_seeded(arms[cand], arms[ref], max(sds[cand], sds[ref]))
        lines += [d7.describe(f"{label[cand]} − {label[ref]} ({why})", result)]
        lines += [d7.near_threshold(result)]
    lines += [
        "",
        "| comparison | enroll_k | metric | mean difference | mean per-fold interval | "
        "intervals above 0 | intervals below 0 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in dict.fromkeys(t[0] for t in tasks):
        part = ci[(ci["comparison"] == name) & ci["metric"].isin(di.METRICS)]
        for (k, metric), g in part.groupby(["enroll_k", "metric"], sort=True):
            lines.append(
                f"| {name} | {k} | {metric} | {g['estimate'].mean():+.4f} | "
                f"[{g['low'].mean():+.4f}, {g['high'].mean():+.4f}] | "
                f"{int((g['low'] > 0).sum())}/{len(g)} | {int((g['high'] < 0).sum())}/{len(g)} |"
            )
    minutes = sum(r["seconds"] for records in pre.values() for r in records.values()) / 60
    minutes += sum(p["seconds"].iloc[0] for ps in parts.values() for p in ps) / 60
    lines.append(
        f"\n- Wall-clock of this record's runs (pre-training, fine-tuning, scoring): "
        f"{minutes:.0f} min."
    )
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
