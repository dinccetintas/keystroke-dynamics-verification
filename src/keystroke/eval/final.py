"""The frozen system scored on a group of subjects: the evaluation set, or a rehearsal fold.

``score_system`` builds the final recipe on ``train`` (E1, cohort and background via
``keystroke.verify.ladder.build_context``) and scores ``group`` under the brief's protocol with
the baseline and the chosen verifier. On the real evaluation, ``train`` is the 34 development
subjects and ``group`` the 17 evaluation subjects; in the dress rehearsal (plan Phase 3, step 7)
they are a development fold's halves, and the scores must equal the ladder's for that fold.

The freeze record (``configs/eval_freeze.yaml``) holds JSON, which is also valid YAML; the lock
(decision 004) only checks that the file is committed and tagged. ``read_freeze`` refuses a record
without the fields the evaluation needs; ``check_record`` refuses one whose thresholds belong to
another verifier or differ from ``configs/thresholds.json``, whose model list this run would not
score, or, for the evaluation, one still marked as a draft. ``code_changed_since_tag`` lists code
changed since the ``pre-eval-freeze`` tag (decision 019 adds this to decision 004's record lock).
"""

import hashlib
import json
import subprocess
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from keystroke.eval.cv import Fold
from keystroke.eval.encoder_cv import PRIMARY, run_fold
from keystroke.eval.scoring import score_group
from keystroke.models.tensors import TimingScaler
from keystroke.models.train import TrainConfig
from keystroke.verify.baseline import ScaledManhattan
from keystroke.verify.ladder import build_context, raw_fit

REQUIRED = (
    "final_verifier",
    "thresholds_verifier",
    "thresholds",
    "bootstrap",
    "robustness",
    "models",
)
MODEL_OPTIONS = (["baseline", "final"], ["baseline", "final", "A0", "A3"])  # decision 019, item 5
FREEZE_TAG = "pre-eval-freeze"
LOCKED_PATHS = ("src", "scripts", "configs", "evaluate.py", "pyproject.toml", "uv.lock")


@dataclass(frozen=True)
class SystemScores:
    """Scores of the baseline and the final verifier on one group, clean and perturbed."""

    baseline: pd.DataFrame
    final: pd.DataFrame
    perturbed: dict[tuple[str, float, int], dict[str, pd.DataFrame]]


def read_freeze(path: Path) -> dict:
    """Read the freeze record.

    Raises:
        ValueError: a required field is missing.

    """
    record = json.loads(path.read_text())
    missing = [field for field in REQUIRED if field not in record]
    if missing:
        raise ValueError(f"{path} lacks {missing}.")
    return record


def check_record(record: dict, thresholds_file: Path, eval_mode: bool) -> None:
    """Refuse a record the run cannot honour.

    Raises:
        ValueError: the thresholds belong to another verifier or differ from ``thresholds_file``;
            the record lists models this run does not score; in eval mode, the record is a draft.

    """
    derived = json.loads(Path(thresholds_file).read_text())
    if not (record["thresholds_verifier"] == derived["verifier"] == record["final_verifier"]):
        raise ValueError(
            f"The thresholds belong to {record['thresholds_verifier']} / {derived['verifier']},"
            f" not to the final verifier {record['final_verifier']}."
        )
    if record["thresholds"] != derived["thresholds"]:
        raise ValueError(f"The record's thresholds differ from {thresholds_file}.")
    if record["models"] not in MODEL_OPTIONS:
        raise ValueError(
            f"This run scores models {MODEL_OPTIONS}, the record lists {record['models']}."
        )
    if "A3" in record["models"] and not record.get("checkpoints"):
        raise ValueError("A3 needs the sha256 of its pre-trained checkpoints in 'checkpoints'.")
    if eval_mode and "DRAFT" in str(record.get("_status", "")).upper():
        raise ValueError("The freeze record is still marked as a draft.")


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_checkpoints(expected: dict[str, str], directory: Path) -> None:
    """Refuse pre-trained checkpoints that are missing or differ from the frozen hashes.

    Raises:
        ValueError: a listed file is missing in ``directory`` or its sha256 differs.

    """
    for name, digest in expected.items():
        path = Path(directory) / name
        if not path.exists() or file_sha256(path) != digest:
            raise ValueError(f"Checkpoint {name} is missing or differs from the freeze record.")


def code_changed_since_tag(repo_root: Path) -> list[str]:
    """Locked paths changed since the freeze tag (working copy against the tag); [] outside git.

    Raises:
        subprocess.CalledProcessError: inside git, the tag is missing.

    """
    if not (Path(repo_root) / ".git").exists():
        return []
    out = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", FREEZE_TAG, "--", *LOCKED_PATHS],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return out.split()


def score_system(
    table: pd.DataFrame,
    train: Collection[str],
    group: Collection[str],
    final_verifier: str,
    perturbed_tables: list[tuple[str, float, int, pd.DataFrame]] = (),
) -> SystemScores:
    """Build the final recipe on ``train`` and score ``group`` with the baseline and it.

    ``perturbed_tables`` (decision 017's grid) hold the same attempts with perturbed timings; the
    templates are fitted on clean enrolment and score each perturbed copy's test rows.

    Raises:
        ValueError: a subject of ``group`` is among ``train``.

    """
    if set(train) & set(group):
        raise ValueError("A scored subject is among the training subjects.")
    ctx = build_context(table, train, group)
    final_fit = raw_fit(final_verifier, ctx)
    baseline, _ = score_group(table, group, ScaledManhattan.fit)
    final, _ = score_group(table, group, final_fit)
    perturbed = {}
    for axis, level, draw, test_table in perturbed_tables:
        perturbed[(axis, level, draw)] = {
            "baseline": score_group(table, group, ScaledManhattan.fit, test_table=test_table)[0],
            "final": score_group(table, group, final_fit, test_table=test_table)[0],
        }
    return SystemScores(baseline=baseline, final=final, perturbed=perturbed)


def score_encoder(
    table: pd.DataFrame,
    train: Collection[str],
    group: Collection[str],
    make_encoder,
    config: TrainConfig,
    scaler: TimingScaler | None = None,
) -> pd.DataFrame:
    """Train a sequence encoder on ``train`` and score ``group`` with D7's primary scorer (V0).

    The training and scoring are ``encoder_cv.run_fold``'s, the code path of the D7 runs, with
    ``train`` as the training half and ``group`` as the validation half; only the primary scores
    are returned (the other scorers and MAP@R it computes are discarded).

    Raises:
        ValueError: a subject of ``group`` is among ``train``.

    """
    if set(train) & set(group):
        raise ValueError("A scored subject is among the training subjects.")
    fold = Fold(repeat=-1, half=-1, train=list(train), val=list(group))
    return run_fold(table, fold, make_encoder, config, scaler).scores[PRIMARY]
