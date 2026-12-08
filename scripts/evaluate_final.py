"""``make eval``: score the frozen system once on the evaluation subjects (Phase 4), or rehearse.

Modes:

- ``eval``: needs the freeze record committed and tagged ``pre-eval-freeze`` (decision 004; the
  loader refuses otherwise). The final recipe is built on the 34 development subjects and scores
  the 17 evaluation subjects. Outputs go to ``outputs/eval/``.
- ``rehearsal --fold N``: the dress rehearsal (plan Phase 3, step 7). The lock stays closed:
  development fold N plays the evaluation set, its training half the development subjects, with
  the draft freeze record. Every check below must pass; outputs go to ``outputs/rehearsal/``.

Every run writes, per model (baseline, final): ``<model>_scores.csv`` in the brief's layout, the
brief's metric table (``evaluate.py``, unchanged), subject-block bootstrap intervals and the paired
difference final minus baseline, the realised TPR / FPR of the frozen thresholds, per-subject
operating points, and the robustness grid of decision 017 (test attempts perturbed, enrolment
clean). With option (ii) of decision 019 (``models`` lists A0 and A3), the sequence encoders are
trained on the training subjects with D7's recipe (``d7_runs.py``, ``d7_intervals.py``) and scored
with V0: per seed the same files as above (``A0_seed100_scores.csv`` ...), a seed summary and the
paired difference A3 minus A0 per seed pair. Each seed's scores are cached as they finish, so a
restart resumes. Checks: 28,560 rows per file, 840 per subject and k, and in rehearsal the scores
equal the ladder's (baseline, final) and D7's (A0, A3) saved scores for that fold.
"""

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import d7_runs as d7  # noqa: E402
import torch  # noqa: E402
from d7_intervals import A3_CONFIG  # noqa: E402
from d8_robustness import perturbed_tables  # noqa: E402

from evaluate import evaluate, operating_points  # noqa: E402
from keystroke.data.cmu import FREEZE_RECORD, load_cmu  # noqa: E402
from keystroke.data.splits import split_subjects  # noqa: E402
from keystroke.eval.bootstrap import bootstrap_ci, paired_difference_ci  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.final import (  # noqa: E402
    check_checkpoints,
    check_record,
    code_changed_since_tag,
    read_freeze,
    score_encoder,
    score_system,
)
from keystroke.eval.scoring import SCORE_COLUMNS  # noqa: E402
from keystroke.eval.thresholds import realised_rates  # noqa: E402
from keystroke.models.gru import GRUEncoder  # noqa: E402
from keystroke.models.pretrain import from_pretrained  # noqa: E402
from keystroke.models.tensors import TimingScaler  # noqa: E402
from keystroke.models.train import TrainConfig  # noqa: E402
from keystroke.models.windows import concat_windows, external_windows  # noqa: E402
from keystroke.paths import REPO_ROOT  # noqa: E402

DRAFT_RECORD = REPO_ROOT / "configs" / "eval_freeze.draft.json"  # never the locked path
THRESHOLDS_FILE = REPO_ROOT / "configs" / "thresholds.json"
ROWS = 17 * 840 * 2


def check_layout(scores: pd.DataFrame, name: str) -> None:
    """Refuse a score file that does not have the protocol's shape.

    Raises:
        RuntimeError: wrong row count, or a subject and k without 840 rows.

    """
    if len(scores) != ROWS:
        raise RuntimeError(f"{name}: {len(scores)} rows, expected {ROWS}.")
    sizes = scores.groupby(["subject", "enroll_k"]).size()
    if not (sizes == 840).all():
        raise RuntimeError(f"{name}: a subject and k without 840 rows.")


def per_subject(scores: pd.DataFrame) -> pd.DataFrame:
    """Operating points of every subject's own scores, per k (input to the per-subject analysis)."""
    rows = [
        {
            "subject": s,
            "enroll_k": k,
            **operating_points(g["label"].to_numpy(), g["score"].to_numpy()),
        }
        for (s, k), g in scores.groupby(["subject", "enroll_k"])
    ]
    return pd.DataFrame(rows)


def robustness(perturbed: dict) -> pd.DataFrame:
    """Pooled metrics of both models at every perturbation level and draw."""
    parts = []
    for (axis, level, draw), by_model in perturbed.items():
        for model, scores in by_model.items():
            m = evaluate(scores)
            parts.append(m.assign(model=model, axis=axis, level=level, draw=draw))
    return pd.concat(parts, ignore_index=True)


def encoder_jobs(checkpoints: dict[str, str]) -> list[tuple]:
    """``(model, seed, factory, config, scaler, checkpoint)`` of decision 019, item 5 (D7's recipe).

    The A3 checkpoints must match the sha256 values frozen in the record.
    """
    a0 = d7.A0_CONFIG
    jobs = [
        ("A0", seed, GRUEncoder, TrainConfig(a0.steps, a0.lr, d7.P, d7.K, seed), None, None)
        for seed in d7.A0_SEEDS
    ]
    check_checkpoints(checkpoints, REPO_ROOT / d7.OUT)
    external = [external_windows(name, "train")[0] for name in d7.SOURCES]
    scaler = TimingScaler.fit(concat_windows(external))
    for seed in d7.A3_SEEDS:
        name = f"a3_seed{seed}.pt"
        if name not in checkpoints:
            raise ValueError(f"The freeze record has no hash for {name}.")
        state = torch.load(REPO_ROOT / d7.OUT / name)
        config = TrainConfig(A3_CONFIG.steps, A3_CONFIG.lr, d7.P, d7.K, seed)
        jobs.append(("A3", seed, from_pretrained(state), config, scaler, checkpoints[name]))
    return jobs


def encoder_scores(
    table, train, group, out: Path, checkpoints: dict[str, str]
) -> dict[tuple[str, int], pd.DataFrame]:
    """Train and score every A0 and A3 seed, reusing a cached seed only if its fingerprint matches.

    The fingerprint holds the training and scored subjects, the recipe and the checkpoint's hash.
    """
    results = {}
    for model, seed, factory, config, scaler, digest in encoder_jobs(checkpoints):
        cache = out / f"{model}_seed{seed}_scores.parquet"
        sidecar = cache.with_suffix(".json")
        fingerprint = {
            "model": model,
            "seed": seed,
            "train": sorted(train),
            "group": sorted(group),
            "config": dataclasses.asdict(config),
            "checkpoint_sha256": digest,
            "scaler": "own training windows" if scaler is None else "external train windows",
        }
        if cache.exists() and sidecar.exists() and json.loads(sidecar.read_text()) == fingerprint:
            results[(model, seed)] = pd.read_parquet(cache)
            continue
        scores = score_encoder(table, train, group, factory, config, scaler)[SCORE_COLUMNS]
        scores.to_parquet(cache)
        sidecar.write_text(json.dumps(fingerprint, indent=2) + "\n")
        results[(model, seed)] = scores
        print(f"scored {model} seed {seed}", flush=True)
    return results


def seed_summary(results: dict[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    """Pooled metrics of each encoder: mean, min and max over its seeds, per k."""
    rows = []
    for (model, seed), scores in results.items():
        m = evaluate(scores)
        rows.append(m[m["view"].str.startswith("pooled")].assign(model=model, seed=seed))
    frame = pd.concat(rows, ignore_index=True)
    metrics = ["auc", "fpr@tpr0.95", "fnr@tnr0.99", "eer"]
    return frame.groupby(["model", "enroll_k"])[metrics].agg(["mean", "min", "max"])


def same_scores(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Whether two score files hold the same rows and scores, in any order."""
    keys = ["subject", "enroll_k", "attempt_subject", "sessionIndex", "rep"]
    a = a.sort_values(keys, ignore_index=True)[SCORE_COLUMNS]
    b = b.sort_values(keys, ignore_index=True)[SCORE_COLUMNS]
    return a.equals(b)


def write_model(scores: pd.DataFrame, name: str, out: Path, boot: dict) -> None:
    """Write the per-model files: scores, metric table, bootstrap intervals, per-subject points."""
    check_layout(scores, name)
    scores[SCORE_COLUMNS].to_csv(out / f"{name}_scores.csv", index=False)
    evaluate(scores).to_csv(out / f"{name}_metrics.csv", index=False)
    bootstrap_ci(scores, n_boot=boot["n_boot"], seed=boot["seed"]).to_csv(
        out / f"{name}_intervals.csv", index=False
    )
    per_subject(scores).to_csv(out / f"{name}_per_subject.csv", index=False)


def main() -> None:
    """Score, check and write every output of one run."""
    torch.set_num_threads(4)  # as in the D7 runs (d7_runs.py, d7_intervals.py)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("eval", "rehearsal"))
    parser.add_argument("--fold", type=int, default=0, help="rehearsal: development fold number")
    parser.add_argument("--no-robustness", action="store_true", help="skip the perturbation grid")
    args = parser.parse_args()

    if args.mode == "eval":
        record = read_freeze(FREEZE_RECORD)
        check_record(record, THRESHOLDS_FILE, eval_mode=True)
        changed = code_changed_since_tag(REPO_ROOT)
        if changed:
            raise RuntimeError(f"Code changed since the freeze tag: {changed}.")
        table = load_cmu(include_eval=True)  # refuses unless the record is committed and tagged
        train, group = split_subjects(table["subject"].unique())
        out = REPO_ROOT / "outputs" / "eval"
    else:
        record = read_freeze(DRAFT_RECORD)
        check_record(record, THRESHOLDS_FILE, eval_mode=False)
        table = load_cmu()  # development subjects only: the lock stays closed
        fold = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))[args.fold]
        train, group = fold.train, fold.val
        out = REPO_ROOT / "outputs" / "rehearsal" / f"r{fold.repeat}h{fold.half}"
    out.mkdir(parents=True, exist_ok=True)

    grid = [] if args.no_robustness else [t for t in perturbed_tables(table) if t[0] != "clean"]
    result = score_system(table, train, group, record["final_verifier"], grid)
    files = {"baseline": result.baseline, "final": result.final}

    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    summary = {
        "mode": args.mode,
        "final_verifier": record["final_verifier"],
        "commit": commit or "outside git",
        "checks": [],
    }
    boot = record["bootstrap"]
    for name, scores in files.items():
        write_model(scores, name, out, boot)
    paired_difference_ci(
        result.baseline,
        result.final,
        n_boot=record["bootstrap"]["n_boot"],
        seed=record["bootstrap"]["seed"],
    ).to_csv(out / "final_minus_baseline.csv", index=False)
    thresholds = {int(k): v for k, v in record["thresholds"].items()}
    realised_rates(result.final, thresholds).to_csv(out / "thresholds_realised.csv", index=False)
    if grid:
        robustness(result.perturbed).to_csv(out / "robustness.csv", index=False)
    encoders = {}
    if "A0" in record["models"]:
        encoders = encoder_scores(table, train, group, out, record["checkpoints"])
        for (model, seed), scores in encoders.items():
            write_model(scores, f"{model}_seed{seed}", out, boot)
        seed_summary(encoders).to_csv(out / "encoders_seed_summary.csv")
        for seed in d7.A3_SEEDS:
            paired_difference_ci(
                encoders[("A0", seed)],
                encoders[("A3", seed)],
                n_boot=boot["n_boot"],
                seed=boot["seed"],
            ).to_csv(out / f"A3_minus_A0_seed{seed}.csv", index=False)
    summary["checks"].append(f"layout: {ROWS} rows per file, 840 per subject and k")

    if args.mode == "rehearsal":
        tag = out.name
        p3 = REPO_ROOT / "outputs" / "p3" / "scores"
        for name, arm in (("baseline", "baseline"), ("final", record["final_verifier"])):
            saved = pd.read_parquet(p3 / arm / f"{tag}.parquet")
            if not same_scores(files[name], saved):
                raise RuntimeError(
                    f"rehearsal: {name} scores differ from the ladder's {arm}/{tag}."
                )
            summary["checks"].append(f"{name} scores equal the ladder's {arm}/{tag} exactly")
        for (model, seed), scores in encoders.items():
            name = f"{model.lower()}_seed{seed}_{tag}"
            saved = pd.read_parquet(REPO_ROOT / d7.OUT / "scores" / f"{name}.parquet")
            if not same_scores(scores, saved):
                raise RuntimeError(f"rehearsal: {model} seed {seed} differs from D7's {name}.")
            summary["checks"].append(f"{model} seed {seed} scores equal D7's {name} exactly")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(evaluate(result.final).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
