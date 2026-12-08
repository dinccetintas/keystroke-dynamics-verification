"""Post-hoc description of the evaluation subjects' per-subject results (Phase 4 report).

Written after the one evaluation run; it reads that run's saved scores and the evaluation
subjects' raw timings and changes nothing that was frozen. Descriptive only: the variables were
chosen after seeing the results, so the correlations generate hypotheses, they confirm none. It
asks what the hardest subjects have in common:

- speed: median time from first key press to Return release in the subject's enrolment rows
  (session 1 reps 1-10 for k = 10, sessions 1-4 for k = 200);
- drift: change of that time from enrolment to test (sessions 5-8), on a log scale;
- spread: standard deviation of log total time in the enrolment rows (overall speed only, not
  the per-key rhythm a template models);
- where the errors come from, per model and from its own scores: the median genuine score, and
  the share of misordered genuine-impostor pairs caused by the single worst impostor. These two
  decompose a subject's AUC rather than explain it independently.

Usage: ``uv run python scripts/eval_subject_analysis.py``; needs ``outputs/eval/`` from
``make eval``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from keystroke.data.cmu import load_cmu
from keystroke.paths import REPO_ROOT

OUT = REPO_ROOT / "outputs" / "eval"
MODELS = ("final", "baseline")
N_SUBJECTS = 17


def timing_profile(table: pd.DataFrame) -> pd.DataFrame:
    """Per subject and k: enrolment typing time and spread, and drift from enrolment to test."""
    dd = [c for c in table.columns if c.startswith("DD.")]
    t = table.assign(log_total=np.log(table[dd].sum(axis=1) + table["H.Return"]))
    rows = []
    for s, g in t.groupby("subject"):
        test = g[g.sessionIndex >= 5].log_total
        enrol = {
            10: g[(g.sessionIndex == 1) & (g.rep <= 10)].log_total,
            200: g[g.sessionIndex <= 4].log_total,
        }
        for k, e in enrol.items():
            rows.append(
                {
                    "subject": s,
                    "enroll_k": k,
                    "enrol_total_s": float(np.exp(e.median())),
                    "abs_drift": float(abs(test.median() - e.median())),
                    "enrol_spread": float(e.std()),
                }
            )
    return pd.DataFrame(rows)


def error_sources(scores: pd.DataFrame, per_subject: pd.DataFrame) -> pd.DataFrame:
    """Per subject and k: median genuine score and the worst impostor's share of the AUC loss."""
    auc = per_subject.set_index(["subject", "enroll_k"]).auc
    rows = []
    for (s, k), g in scores.groupby(["subject", "enroll_k"]):
        gen = g[g.label == 1].score.to_numpy()
        imp = g[g.label == 0]
        # misordered pairs per impostor subject; ties count half, as in roc_auc_score
        mis = {}
        for a, h in imp.groupby("attempt_subject"):
            x = h.score.to_numpy()[:, None]
            mis[a] = float((x > gen).sum() + 0.5 * (x == gen).sum())
        total = sum(mis.values())
        loss = total / (len(gen) * len(imp))
        if not np.isclose(loss, 1 - auc[(s, k)], atol=1e-9):
            raise ValueError(f"pair count disagrees with the scorer's AUC for {s}, k = {k}")
        top = max(mis, key=mis.get) if total else None
        rows.append(
            {
                "subject": s,
                "enroll_k": k,
                "genuine_median": float(np.median(gen)),
                "top_impostor": top,
                "top_impostor_share": mis[top] / total if total else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Join per-subject AUC with timing profile and error sources; print rank correlations."""
    table = load_cmu(include_eval=True)  # refuses unless the freeze record is committed and tagged
    per = {m: pd.read_csv(OUT / f"{m}_per_subject.csv") for m in MODELS}
    subjects = sorted(per["final"].subject.unique())
    if len(subjects) != N_SUBJECTS:
        raise ValueError(f"expected {N_SUBJECTS} evaluation subjects, found {len(subjects)}")
    out = timing_profile(table[table.subject.isin(subjects)])
    for m in MODELS:
        src = error_sources(pd.read_csv(OUT / f"{m}_scores.csv"), per[m])
        src = per[m][["subject", "enroll_k", "auc"]].merge(
            src, on=["subject", "enroll_k"], validate="one_to_one"
        )
        src = src.rename(
            columns={c: f"{c}_{m}" for c in src.columns if c not in ("subject", "enroll_k")}
        )
        out = out.merge(src, on=["subject", "enroll_k"], validate="one_to_one")
    if len(out) != 2 * N_SUBJECTS:
        raise ValueError("merge lost rows")
    out.to_csv(OUT / "subject_analysis.csv", index=False)

    pd.set_option("display.width", 220)
    shared = ["enrol_total_s", "abs_drift", "enrol_spread"]
    for k in (10, 200):
        d = out[out.enroll_k == k].sort_values("auc_final")
        print(f"\nenroll_k = {k}")
        print(d.drop(columns=["enroll_k"]).round(3).to_string(index=False))
        for m in MODELS:
            for col in shared + [f"genuine_median_{m}", f"top_impostor_share_{m}"]:
                r, p = spearmanr(d[f"auc_{m}"], d[col], nan_policy="omit")
                print(f"  spearman(auc_{m}, {col}) = {r:+.2f} (p = {p:.4f})")


if __name__ == "__main__":
    main()
