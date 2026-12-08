"""D4 / E1: the linear embedding (decision 008, item 9), WCCN and then LDA, on dev-CV.

Per fold, on the training half only (leakage refused by ``training_rows``): the 19 encoder
inputs (clipped, no Enter) are standardised per position, then WCCN or LDA (all C - 1
directions) is fitted with subject labels. The validation half is embedded and scored by the
primary scorer and the diagnostic panel (``score_fold``). The per-position no-learning row is
recomputed through the same path as the reference. Comparisons use decision 002's rule; per-k
differences and fold signs are also reported (P13 is a per-k prediction). Deterministic: no
seeds. Development subjects only; appended to ``docs/experiments.md``.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # evaluate.py at the root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_baseline import LOG, commit_id  # noqa: E402
from transform_ablation import describe, features  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import TIMING_COLUMNS, load_cmu  # noqa: E402
from keystroke.eval.compare import FOLD, POOLED, THRESHOLD, compare_arms  # noqa: E402
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves  # noqa: E402
from keystroke.eval.encoder_cv import PRIMARY, SCORERS, score_fold, training_rows  # noqa: E402
from keystroke.eval.scoring import score_group  # noqa: E402
from keystroke.models.inputs import Standardiser  # noqa: E402
from keystroke.models.linear import fit_lda, fit_wccn  # noqa: E402
from keystroke.verify.baseline import ScaledManhattan  # noqa: E402

ARMS = ("control (per position)", "E1 WCCN", "E1b LDA")


def per_k_signs(candidate: pd.DataFrame, reference: pd.DataFrame) -> str:
    """Per enrolment size: 10-fold mean AUC difference and folds positive (descriptive)."""
    pooled = [
        f[f["view"] == POOLED].set_index([*FOLD, "enroll_k"])["auc"] for f in (candidate, reference)
    ]
    diff = (pooled[0] - pooled[1]).groupby(level="enroll_k")
    parts = []
    for k, group in diff:
        positive, n = int((group > 0).sum()), len(group)
        beats = "yes" if group.mean() > THRESHOLD and positive >= 8 else "no"
        parts.append(f"k = {k}: {group.mean():+.4f}, {positive}/{n} folds positive, beats: {beats}")
    return "; ".join(parts)


def main() -> None:
    """Score the baseline and three arms on every fold, compare, print and log."""
    table = load_cmu()
    fold_list = folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))
    metrics = {"baseline": [], **{arm: [] for arm in ARMS}}
    retrieval = {arm: [] for arm in ARMS}
    dims = []
    for fold in fold_list:
        train = training_rows(table, fold)
        tag = {"repeat": fold.repeat, "half": fold.half}
        base, _ = score_group(table, fold.val, ScaledManhattan.fit)
        metrics["baseline"].append(evaluate(base).assign(**tag))

        scaler = Standardiser.fit(features(train[TIMING_COLUMNS].to_numpy(), log=False))
        x = scaler.apply(features(train[TIMING_COLUMNS].to_numpy(), log=False))
        y = train["subject"].to_numpy()
        wccn, lda = fit_wccn(x, y), fit_lda(x, y)
        dims.append(lda.matrix.shape[1])

        def inputs(rows: np.ndarray, s: Standardiser = scaler) -> np.ndarray:
            return s.apply(features(rows, log=False))

        transforms = {
            "control (per position)": inputs,
            "E1 WCCN": lambda r, e=wccn, f=inputs: e.apply(f(r)),
            "E1b LDA": lambda r, e=lda, f=inputs: e.apply(f(r)),
        }
        for arm, transform in transforms.items():
            _, fold_metrics, map_r = score_fold(table, fold, transform)
            metrics[arm].append(fold_metrics.assign(**tag))
            retrieval[arm].append(map_r)

    tables = {name: pd.concat(rows, ignore_index=True) for name, rows in metrics.items()}
    primary = {
        name: (frame if name == "baseline" else frame[frame["scorer"] == PRIMARY])
        for name, frame in tables.items()
    }
    lines = [
        f"## linear — E1 (WCCN) and E1b (LDA, all C − 1 directions) on the 19 encoder inputs "
        f"({date.today()}, commit `{commit_id()}`)",
        "",
        "- Command: `uv run python scripts/linear_embedding.py`. Decision 008, item 9. Fitted"
        " per fold on the training half (per-position standardisation, then WCCN or LDA with"
        f" subject labels); deterministic. LDA kept {sorted(set(dims))} directions of 19.",
        "",
        "| arm | enroll_k | pooled AUC | pooled EER | pooled FNR@TNR99 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, frame in primary.items():
        pooled = frame[frame["view"] == POOLED]
        for k, group in pooled.groupby("enroll_k"):
            cells = [
                f"{group[m].mean():.4f} ({group[m].std():.4f})"
                for m in ("auc", "eer", "fnr@tnr0.99")
            ]
            lines.append(f"| {name} | {k} | " + " | ".join(cells) + " |")
    lines += ["", "Diagnostic panel (pooled AUC, mean over k and folds; never used to select):", ""]
    header = "| arm | " + " | ".join(SCORERS) + " | MAP@R |"
    lines += [header, "| --- |" + " --- |" * (len(SCORERS) + 1)]
    for arm in ARMS:
        pooled = tables[arm][tables[arm]["view"] == POOLED]
        cells = [f"{pooled[pooled['scorer'] == s]['auc'].mean():.4f}" for s in SCORERS]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {np.mean(retrieval[arm]):.4f} |")
    lines.append("")
    pairs = [
        ("E1 WCCN minus control (per position)", "E1 WCCN", "control (per position)"),
        ("E1 WCCN minus baseline", "E1 WCCN", "baseline"),
        ("E1b LDA minus E1 WCCN", "E1b LDA", "E1 WCCN"),
        ("E1b LDA minus baseline", "E1b LDA", "baseline"),
    ]
    for label, cand, ref in pairs:
        lines.append(describe(label, compare_arms(primary[cand], primary[ref])))
        lines.append(f"  - Per k: {per_k_signs(primary[cand], primary[ref])}.")
    entry = "\n".join(lines) + "\n"
    print(entry)
    with LOG.open("a") as handle:
        handle.write("\n" + entry)


if __name__ == "__main__":
    main()
