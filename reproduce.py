"""Rebuild the two delivered score files from a clean checkout and check them.

Fits the frozen final system (E1 + V1b) and the baseline on the 34 development subjects, scores the
17 evaluation subjects as in the one evaluation run (configs/eval_freeze.yaml), writes everything to
outputs/reproduce/ and compares the score files and tables with the committed ones. The GRU rows
(A0, A3) need the external data and the pre-trained checkpoints (README, "Reproducing the results").

Run with `make reproduce` (downloads CMU first) or `uv run python reproduce.py`.
"""

import filecmp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
from d8_robustness import perturbed_tables  # noqa: E402
from evaluate_final import THRESHOLDS_FILE, robustness, write_model  # noqa: E402

from evaluate import evaluate  # noqa: E402
from keystroke.data.cmu import FREEZE_RECORD, load_cmu  # noqa: E402
from keystroke.data.splits import split_subjects  # noqa: E402
from keystroke.eval.bootstrap import paired_difference_ci  # noqa: E402
from keystroke.eval.final import check_record, read_freeze, score_system  # noqa: E402
from keystroke.eval.thresholds import realised_rates  # noqa: E402

DELIVERED = ROOT / "outputs" / "scores"
TABLES = ROOT / "docs" / "report" / "tables"


def main() -> int:
    """Score both systems, write the outputs and return 1 if any file differs."""
    record = read_freeze(FREEZE_RECORD)
    check_record(record, THRESHOLDS_FILE, eval_mode=True)
    table = load_cmu(include_eval=True)
    train, test = split_subjects(table["subject"].unique())
    grid = [t for t in perturbed_tables(table) if t[0] != "clean"]
    result = score_system(table, train, test, record["final_verifier"], grid)

    out = ROOT / "outputs" / "reproduce"
    out.mkdir(parents=True, exist_ok=True)
    for name, scores in (("baseline", result.baseline), ("final", result.final)):
        write_model(scores, name, out, record["bootstrap"])
    boot = record["bootstrap"]
    paired_difference_ci(
        result.baseline, result.final, n_boot=boot["n_boot"], seed=boot["seed"]
    ).to_csv(out / "final_minus_baseline.csv", index=False)
    thresholds = {int(k): v for k, v in record["thresholds"].items()}
    realised_rates(result.final, thresholds).to_csv(out / "thresholds_realised.csv", index=False)
    robustness(result.perturbed).to_csv(out / "robustness.csv", index=False)

    checks = [
        (out / f"{m}_scores.csv", DELIVERED / f"{m}_scores.csv") for m in ("baseline", "final")
    ]
    checks += [
        (p, TABLES / p.name)
        for p in sorted(out.glob("*.csv"))
        if not p.name.endswith("_scores.csv")
    ]
    failed = [b.name for a, b in checks if not filecmp.cmp(a, b, shallow=False)]
    for model in ("baseline", "final"):
        print(f"\n{model} (evaluate.py on {out / f'{model}_scores.csv'}):")
        print(evaluate(pd.read_csv(out / f"{model}_scores.csv")).to_string(index=False))
    print(f"\n{len(checks) - len(failed)} of {len(checks)} files identical to the committed ones.")
    if failed:
        print("Different:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
