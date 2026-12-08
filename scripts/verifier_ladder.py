"""Phase 3: the verifier ladder on E1, as decision 018 fixes it (stages A, B and C).

Per fold (decision 001), on the training half only, ``keystroke.verify.ladder.build_context``
fits E1 (mean fill) and builds the cohort attempts, cohort templates and two-class background
from training subjects; validation subjects are refused. The validation half is scored by every
arm with ``score_group`` and ``evaluate.py``. Rules (``keystroke.verify.ladder``):

- Stage A: V1a, V1b, V2a, V2b against the incumbent (V0 first) -> one-class winner O. V2c is a
  diagnostic, never selected.
- Stage B: V3 against O -> winner W, loser L.
- Stage C: Z-, T- and S-norm on W (decides) and on L (reported only).

A deciding comparison within 0.002 of the 0.011 threshold stops the run (exit code 2) until an
A/A threshold for it is in ``outputs/p3/aa_thresholds.json`` (``scripts/verifier_aa.py``;
decision 018, item 6). V0 must reproduce entry "linear" (PV0) before any call.

Deterministic. Scores, metrics and fitted parameters go to ``outputs/p3/`` (not committed); a
rerun reuses saved scores only if the arm's settings manifest matches. ``--log`` appends the
entry to ``docs/experiments.md``. Development subjects only. Intervals: ``verifier_intervals.py``.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import load_cmu  # noqa: E402
from keystroke.eval.cohort import BACKGROUND_SESSIONS  # noqa: E402
from keystroke.eval.compare import FOLD, GUARDRAILS, POOLED, Comparison, compare_arms  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, Fold, folds, load_halves  # noqa: E402
from keystroke.eval.protocol import ENROLL_KS  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.paths import REPO_ROOT  # noqa: E402
from keystroke.verify import oneclass, twoclass  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402
from keystroke.verify.ladder import (  # noqa: E402
    PARENT,
    STAGE_A,
    BorderlineError,
    Context,
    Step,
    build_context,
    champion,
    choose_norm,
    decide,
    raw_fit,
)
from keystroke.verify.normalise import MODES  # noqa: E402
from keystroke.verify.twoclass import LogisticVerifier  # noqa: E402

OUT = REPO_ROOT / "outputs" / "p3"
AA_PATH = OUT / "aa_thresholds.json"
LINEAR_V0 = {10: 0.8607, 200: 0.9436}  # docs/experiments.md, entry "linear"
SETTINGS = {  # any change makes saved scores stale (manifest check)
    "fill": "mean",
    "n0": oneclass.N0,
    "variance_floor": oneclass.VARIANCE_FLOOR,
    "C": twoclass.C,
    "max_iter": twoclass.MAX_ITER,
    "background_sessions": list(BACKGROUND_SESSIONS),
    "cohort": "sessions 5-8, reps 1-10",
}
DESCRIPTION = {
    "baseline": "scaled Manhattan, raw 31 features",
    "V0": "mean Euclidean to each unit enrolment point (current)",
    "V1a": "cosine to the enrolment centroid",
    "V1b": "nearest enrolment point (unit vectors)",
    "V2a": "Euclidean to the centroid, no unit-length step",
    "V2b": f"V2a with the person's spread shrunk to 1 (n0 = {oneclass.N0:g})",
    "V2c": "V2a with the person's spread only (n0 = 0), diagnostic",
    "V3": "logistic regression against the background (C = 1, balanced)",
}


def tag(fold: Fold) -> str:
    """File stem of a fold."""
    return f"r{fold.repeat}h{fold.half}"


def check_manifest(name: str) -> None:
    """Write the arm's manifest, or refuse saved scores made under other settings.

    Raises:
        RuntimeError: saved scores exist for ``name`` under different settings.

    """
    folder = OUT / "scores" / name
    path = folder / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings"] != SETTINGS:
            raise RuntimeError(f"{folder} was made with other settings; move it away to rerun.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"settings": SETTINGS, "commit": commit_id()}, indent=2) + "\n")


def save_parameters(fold: Fold, ctx: Context, name: str, templates: dict) -> None:
    """Save E1's fitted numbers per fold and, for V3, every logistic template's coefficients."""
    params = OUT / "params"
    params.mkdir(parents=True, exist_ok=True)
    e1_file = params / f"e1_{tag(fold)}.npz"
    if not e1_file.exists():
        np.savez(
            e1_file,
            position_mean=ctx.e1.position.mean,
            position_std=ctx.e1.position.std,
            wccn_mean=ctx.e1.wccn.mean,
            wccn_matrix=ctx.e1.wccn.matrix,
        )
    if name == "V3":
        keys = sorted(templates)
        inner = [templates[key].inner for key in keys]
        assert all(isinstance(t, LogisticVerifier) for t in inner)
        np.savez(
            params / f"v3_{tag(fold)}.npz",
            subject=np.array([s for s, _ in keys]),
            enroll_k=np.array([k for _, k in keys]),
            coef=np.stack([t.coef for t in inner]),
            intercept=np.array([t.intercept for t in inner]),
        )


def run_arms(
    table: pd.DataFrame, fold_list: list[Fold], names: list[str]
) -> dict[str, pd.DataFrame]:
    """Score ``names`` on every fold; a fold's context is built only if a score is missing."""
    for name in names:
        check_manifest(name)
    rows: dict[str, list[pd.DataFrame]] = {name: [] for name in names}
    for fold in fold_list:
        ctx: Context | None = None
        for name in names:
            path = OUT / "scores" / name / f"{tag(fold)}.parquet"
            if path.exists():
                scores = pd.read_parquet(path)
            elif name == "baseline":
                scores, _ = score_group(table, fold.val, ScaledManhattan.fit)
            else:
                ctx = ctx or build_context(table, fold.train, fold.val)
                scores, templates = score_group(table, fold.val, raw_fit(name, ctx))
                save_parameters(fold, ctx, name, templates)
            if not path.exists():
                scores.to_parquet(path)
            rows[name].append(evaluate(scores).assign(repeat=fold.repeat, half=fold.half))
        print(f"fold {tag(fold)} done", flush=True)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in rows.items()}


def guardrails_per_k(candidate: pd.DataFrame, reference: pd.DataFrame) -> str:
    """Per-k 10-fold mean change of each guardrail (descriptive; P48 reads FNR@TNR99 per k)."""
    pooled = [
        f[f["view"] == POOLED].set_index([*FOLD, "enroll_k"])[list(GUARDRAILS)]
        for f in (candidate, reference)
    ]
    diff = (pooled[0] - pooled[1]).groupby(level="enroll_k").mean()
    return "; ".join(
        f"k = {k}: " + ", ".join(f"{m} {row[m]:+.4f}" for m in GUARDRAILS)
        for k, row in diff.iterrows()
    )


def describe(label: str, c: Comparison, candidate: pd.DataFrame, reference: pd.DataFrame) -> str:
    """One log line for a decision 002 comparison, with per-k AUC and guardrail changes."""
    per_k = ", ".join(f"k = {k}: {v:+.4f}" for k, v in c.per_k.items())
    guard = ", ".join(f"{m} {v:+.4f}" for m, v in c.guardrail_worsening.items())
    return (
        f"- {label}: **{c.mean_difference:+.4f}** pooled AUC (mean over k), positive in "
        f"{c.folds_positive} of {c.n_folds} folds, **{c.verdict}** (AUC {per_k}; guardrail "
        f"worsening, mean over k: {guard}; per k: {guardrails_per_k(candidate, reference)})."
    )


def step_line(step: Step, metrics: dict[str, pd.DataFrame]) -> str:
    """Log line of a deciding step, naming its threshold."""
    label = f"{step.candidate} minus {step.reference} (decides, threshold {step.threshold:.3f})"
    return describe(label, step.comparison, metrics[step.candidate], metrics[step.reference])


def line(metrics: dict[str, pd.DataFrame], cand: str, ref: str, note: str) -> str:
    """Log line of a reported comparison under the standard threshold."""
    c = compare_arms(metrics[cand], metrics[ref])
    return describe(f"{cand} minus {ref} ({note})", c, metrics[cand], metrics[ref])


def summary_table(metrics: dict[str, pd.DataFrame]) -> list[str]:
    """Pooled AUC, EER, FNR@TNR99, FPR@TPR95 per k and per-subject mean AUC, 10-fold mean (sd)."""
    lines = [
        "| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 | pooled FPR@TPR95 "
        "| per-subject mean AUC |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, frame in metrics.items():
        for k in ENROLL_KS:
            pooled = frame[(frame["view"] == POOLED) & (frame["enroll_k"] == k)]
            subj = frame[(frame["view"] == "per-subject mean") & (frame["enroll_k"] == k)]
            cells = [
                f"{pooled[m].mean():.4f} ({pooled[m].std():.4f})"
                for m in ("auc", "eer", "fnr@tnr0.99", "fpr@tpr0.95")
            ]
            cells.append(f"{subj['auc'].mean():.4f}")
            lines.append(f"| {name} | {k} | " + " | ".join(cells) + " |")
    return lines


def mean_over_k(frame: pd.DataFrame) -> float:
    """10-fold mean of pooled AUC averaged over k."""
    pooled = frame[frame["view"] == POOLED]
    return float(pooled.groupby(FOLD)["auc"].mean().mean())


def check_v0(metrics: dict[str, pd.DataFrame]) -> str:
    """PV0: V0 must reproduce entry "linear" before any call.

    Raises:
        RuntimeError: a per-k mean differs from the logged value at the fourth decimal.

    """
    v0 = metrics["V0"]
    means = v0[v0["view"] == POOLED].groupby("enroll_k")["auc"].mean()
    for k, logged in LINEAR_V0.items():
        if round(float(means[k]), 4) != logged:
            raise RuntimeError(f"V0 at k = {k}: {means[k]:.6f}, entry 'linear' {logged}.")
    return f"k = 10 {means[10]:.4f}, k = 200 {means[200]:.4f} (entry 'linear': 0.8607, 0.9436)"


def main() -> int:
    """Run stages A, B and C, apply decision 018's rules, print and log."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    aa = json.loads(AA_PATH.read_text()) if AA_PATH.exists() else {}
    metrics = run_arms(table, fold_list, ["baseline", "V0", *STAGE_A, "V2c", "V3"])
    pv0 = check_v0(metrics)

    try:
        one_class, steps_a = champion(metrics, aa)
        step_b = decide(metrics, "V3", one_class, aa)
        winner = "V3" if step_b.wins else one_class
        loser = one_class if winner == "V3" else "V3"
        metrics.update(
            run_arms(table, fold_list, [f"{a}+{m}" for a in (winner, loser) for m in MODES])
        )
        chosen, steps_c = choose_norm(metrics, winner, aa)
    except BorderlineError as error:
        print(f"STOPPED: {error}")
        return 2
    final = winner if chosen == "none" else f"{winner}+{chosen}"
    steps = [*steps_a, step_b, *steps_c]

    report = [
        f"## p3-ladder — decision 018's verifier ladder on E1 "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/verifier_ladder.py --log`. E1 refitted per fold (mean"
        " fill); cohort (sessions 5-8, reps 1-10), cohort templates and background (sessions 1-4,"
        " reps 1-10) from training-half subjects only. Deterministic. Development subjects only."
        f" A/A thresholds used: {aa or 'none'}.",
        f"- PV0 check, V0 pooled AUC: {pv0}.",
        "",
        "| arm | what it is | pooled AUC, mean over k |",
        "| --- | --- | --- |",
    ]
    for name in metrics:
        base, _, mode = name.partition("+")
        what = DESCRIPTION[base] + (f", {mode.upper()}-norm" if mode else "")
        report.append(f"| {name} | {what} | {mean_over_k(metrics[name]):.4f} |")
    report += ["", *summary_table(metrics), "", "**Stage A (one-class, champion rule):**", ""]
    report += [step_line(s, metrics) for s in steps_a]
    report.append(f"- One-class winner O = **{one_class}**.")
    report += ["", "Parents (decision 018, item 8; reported):", ""]
    report += [line(metrics, arm, parent, "against its parent") for arm, parent in PARENT.items()]
    report += ["", "**Stage B (one-class against two-class):**", "", step_line(step_b, metrics)]
    report.append(line(metrics, one_class, "V3", "reported"))
    report.append(f"- Stage-B winner W = **{winner}**; loser L = {loser}.")
    report += ["", f"**Stage C (normalisation on W = {winner}):**", ""]
    report += [step_line(s, metrics) for s in steps_c]
    report += [line(metrics, f"{loser}+{m}", loser, "reported, never selects") for m in MODES]
    report.append(f"- Normalisation chosen: **{chosen}**. Final verifier: **{final}**.")
    report += ["", "**Against the baseline and V0 (reported):**", ""]
    for name in metrics:
        if name != "baseline":
            report.append(line(metrics, name, "baseline", "reported"))
        if name not in ("baseline", "V0"):
            report.append(line(metrics, name, "V0", "reported"))
    entry = "\n".join(report) + "\n"
    print(entry)
    (OUT / "ladder_entry.md").write_text(entry)
    choice = {
        "one_class": one_class,
        "winner": winner,
        "loser": loser,
        "norm": chosen,
        "final": final,
        "deciding": [{"candidate": s.candidate, "reference": s.reference} for s in steps],
        "commit": commit_id(),
    }
    (OUT / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    if "--log" in sys.argv:
        with LOG.open("a") as handle:
            handle.write("\n" + entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
