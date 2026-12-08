"""D6 pilot (decisions 007 and 011): pre-training cost, the sanity gate, and the step count.

A1 (Aalto only) is pre-trained with seed 0 to 50,000 steps. The sanity gate (Aalto: 500 val users;
CA-159: all 31 val users, transfer, descriptive) is computed for the untrained encoder and at
5,000, 10,000, 20,000 and 50,000 steps. Decision 011's rule then fixes the pre-training step
count. Fine-tuning time of A0 and A1 on the tuning fold is measured (500 steps, lr 0.0003,
decision 010) **without scoring anything on CMU**. The scaler shift from adding the tuning fold's
CMU windows is logged (decision 011, choice 2). Weights go to ``outputs/`` (not committed).
Appended to ``docs/experiments.md``.
"""

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402

from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import training_windows  # noqa: E402
from keystroke.eval.gate import AALTO_GATE_USERS, gate_auc, gate_trials, gate_users  # noqa: E402
from keystroke.eval.inner import tuning_fold  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.inputs import clip_timings  # noqa: E402
from keystroke.models.pretrain import from_pretrained, pretrain  # noqa: E402
from keystroke.models.sampler import PKSampler  # noqa: E402
from keystroke.models.tensors import TimingScaler, encoder_arrays  # noqa: E402
from keystroke.models.train import TrainConfig, embed, train_encoder  # noqa: E402
from keystroke.models.windows import Windows, external_windows  # noqa: E402

SEED = 0
MAX_STEPS = 50_000
CHECKPOINTS = (5_000, 10_000, 20_000, 50_000)
MIN_GAIN = 0.01  # decision 011, choice 1
FINE_TUNE = TrainConfig(steps=500, lr=3e-4, p=12, k=4, seed=SEED)  # decision 010
OUT = Path("outputs") / "pilot"


def choose_steps(curve: dict[int, float]) -> int:
    """Decision 011: first checkpoint whose next one adds less than 0.01; else the last."""
    points = sorted(curve)
    for here, after in zip(points, points[1:], strict=False):
        if curve[after] - curve[here] < MIN_GAIN:
            return here
    return points[-1]


def gate_set(windows: Windows, users: list[str]):
    """Return the gate users' windows and their trials, indexed into that subset."""
    subset = windows.take(np.flatnonzero(np.isin(windows.subject, users)))
    return subset, gate_trials(subset, users)


def combined_shift(external: Windows, cmu: Windows, ext: TimingScaler) -> dict[str, float]:
    """Relative change of each scaler statistic if the CMU windows were added."""
    holds, flights = [], []
    for w in (external, cmu):
        h, f = clip_timings(w.hold, w.flight)
        holds.append(h.ravel())
        flights.append(f.ravel())
    h, f = np.concatenate(holds), np.concatenate(flights)
    both = {
        "hold_mean": np.nanmean(h),
        "hold_std": np.nanstd(h),
        "flight_mean": np.nanmean(f),
        "flight_std": np.nanstd(f),
    }
    return {name: abs(value / getattr(ext, name) - 1) for name, value in both.items()}


def main() -> None:
    """Run the pilot, print and log."""
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    aalto, aalto_log = external_windows("aalto", "train")
    scaler = TimingScaler.fit(aalto)
    aalto_val, _ = external_windows("aalto", "val")
    ca159_val, _ = external_windows("ca159", "val")
    gates = {
        "aalto": gate_set(aalto_val, gate_users(aalto_val, AALTO_GATE_USERS)),
        "ca159": gate_set(ca159_val, sorted(set(ca159_val.subject))),
    }
    arrays = {name: encoder_arrays(w, scaler) for name, (w, _) in gates.items()}

    def gate(encoder) -> dict[str, float]:
        return {n: gate_auc(embed(encoder, arrays[n]), gates[n][1]) for n in gates}

    start = time.perf_counter()
    random_gate = gate(GRUEncoder(SEED))
    gate_seconds = time.perf_counter() - start
    curve, gate_time = {}, [0.0]

    def on_step(step: int, encoder) -> None:
        if step in CHECKPOINTS:
            t = time.perf_counter()
            curve[step] = gate(encoder)
            torch.save(encoder.state_dict(), OUT / f"a1_seed{SEED}_step{step}.pt")
            gate_time[0] += time.perf_counter() - t
            print(f"step {step}: {curve[step]}", flush=True)

    start = time.perf_counter()
    _, losses = pretrain(aalto, scaler, MAX_STEPS, SEED, on_step=on_step)
    train_seconds = time.perf_counter() - start - gate_time[0]
    steps = choose_steps({s: v["aalto"] for s, v in curve.items()})

    table = load_cmu()
    fold = tuning_fold(folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique()))))
    cmu = training_windows(table, fold)
    shift = combined_shift(aalto, cmu, scaler)
    fine_tune = {}
    state = torch.load(OUT / f"a1_seed{SEED}_step{steps}.pt")
    for arm, factory, arm_scaler in (
        ("A0", GRUEncoder, TimingScaler.fit(cmu)),
        ("A1", from_pretrained(state), scaler),
    ):
        sampler = PKSampler(cmu.subject, cmu.unit, FINE_TUNE.p, FINE_TUNE.k, FINE_TUNE.seed)
        t = time.perf_counter()
        train_encoder(factory(SEED), encoder_arrays(cmu, arm_scaler), sampler, FINE_TUNE)
        fine_tune[arm] = time.perf_counter() - t

    ms_step = 1000 * train_seconds / MAX_STEPS
    lines = [
        f"## pilot — D6: A1 pre-training cost, sanity gate, step count ({date.today()}, "
        f"commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/pilot.py`. Decisions 007 (pilot) and 011. Seed 0. "
        f"Aalto train: {aalto_log}. No CMU metric computed.",
        f"- Gate sets: Aalto {len(gates['aalto'][1])} users, CA-159 {len(gates['ca159'][1])} users "
        f"(eligible trials). One gate evaluation ≈ {gate_seconds:.1f} s.",
        "",
        "| encoder | Aalto gate AUC | CA-159 gate AUC (transfer) | loss (mean of last 500 steps) |",
        "| --- | --- | --- | --- |",
        f"| random weights | {random_gate['aalto']:.4f} | {random_gate['ca159']:.4f} | — |",
    ]
    for step, values in sorted(curve.items()):
        lines.append(
            f"| A1, {step:,} steps | {values['aalto']:.4f} | {values['ca159']:.4f} | "
            f"{np.mean(losses[step - 500 : step]):.3f} |"
        )
    margin = curve[steps]["aalto"] - random_gate["aalto"]
    lines += [
        "",
        f"- Pre-training: {ms_step:.1f} ms per step ({train_seconds / 60:.1f} min for "
        f"{MAX_STEPS:,} steps, gate time excluded).",
        f"- **Decision 011 rule → pre-training steps: {steps:,}.** Gate margin over random weights "
        f"at that point: Aalto {margin:+.4f}, CA-159 "
        f"{curve[steps]['ca159'] - random_gate['ca159']:+.4f} (pass needs ≥ 0.05).",
        f"- Fine-tuning time on the tuning fold (500 steps): A0 {fine_tune['A0']:.1f} s, "
        f"A1 {fine_tune['A1']:.1f} s.",
        "- Scaler shift if the tuning fold's CMU training windows were added to Aalto's: "
        + ", ".join(f"{k} {100 * v:.2f}%" for k, v in shift.items())
        + ".",
    ]
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
