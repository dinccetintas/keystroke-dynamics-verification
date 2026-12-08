"""Load the CMU keystroke benchmark, check its layout and keep evaluation subjects locked.

The file has one row per attempt at typing ``.tie5Roanl`` followed by Return: subject,
session (1-8), repetition (1-50) and 31 timings in seconds. For each key there is a hold
time ``H.<key>``; between consecutive keys there is a keydown-keydown time ``DD.<a>.<b>``
and a keyup-keydown time ``UD.<a>.<b>`` (negative when the next key is pressed before the
previous one is released).

Lockbox (decisions 001 and 004): by default only development subjects are returned.
Evaluation subjects are available only once the freeze record ``configs/eval_freeze.yaml``
is frozen: inside a git checkout, committed in the commit tagged ``pre-eval-freeze`` and
unchanged since; outside git (the submission archive), present.

The layout checks run on the whole file, evaluation subjects included. They count rows,
compare labels and check that no timing is missing; they compute no statistic from any
timing, and their only outcome is pass or ``SchemaError``.
"""

import subprocess
from pathlib import Path

import pandas as pd

from keystroke.data.download import CMU_PATH
from keystroke.data.splits import split_subjects
from keystroke.paths import REPO_ROOT

FREEZE_RECORD = REPO_ROOT / "configs" / "eval_freeze.yaml"
FREEZE_TAG = "pre-eval-freeze"

KEYS = ["period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return"]
ID_COLUMNS = ["subject", "sessionIndex", "rep"]
TIMING_COLUMNS = [f"H.{KEYS[0]}"] + [
    column
    for previous, key in zip(KEYS, KEYS[1:], strict=False)
    for column in (f"DD.{previous}.{key}", f"UD.{previous}.{key}", f"H.{key}")
]
COLUMNS = ID_COLUMNS + TIMING_COLUMNS

N_SUBJECTS = 51
N_SESSIONS = 8
N_REPS = 50


class SchemaError(ValueError):
    """The file does not have the layout of the published CMU benchmark."""


class EvalLockedError(PermissionError):
    """Evaluation subjects were requested before the freeze record exists."""


def validate(table: pd.DataFrame) -> None:
    """Raise ``SchemaError`` unless ``table`` has exactly the published CMU layout.

    Checked: column names and order; no missing timing; 51 subjects; every subject has
    each (session 1-8, rep 1-50) pair exactly once.
    """
    if list(table.columns) != COLUMNS:
        raise SchemaError(f"Columns differ from the CMU layout: {list(table.columns)}")
    if table[TIMING_COLUMNS].isna().any().any():
        raise SchemaError("Some timings are missing.")
    if table["subject"].nunique() != N_SUBJECTS:
        raise SchemaError(f"Expected {N_SUBJECTS} subjects, found {table['subject'].nunique()}.")
    if table.duplicated(ID_COLUMNS).any():
        raise SchemaError("Some (subject, session, rep) attempts appear more than once.")
    in_range = table["sessionIndex"].between(1, N_SESSIONS) & table["rep"].between(1, N_REPS)
    if not in_range.all():
        raise SchemaError("Some sessions or repetitions are outside 1-8 and 1-50.")
    # No duplicates and all labels in range: 400 rows per subject means the full grid.
    counts = table.groupby("subject").size()
    if (counts != N_SESSIONS * N_REPS).any():
        raise SchemaError(f"Subjects without 400 attempts: {counts[counts != 400].to_dict()}")


def freeze_is_committed(record: Path, repo_root: Path = REPO_ROOT) -> bool:
    """Return whether the freeze record unlocks evaluation subjects (decision 004).

    Inside a git checkout the record must exist in the commit tagged ``pre-eval-freeze``
    and be unchanged in the working tree since that tag. Outside git, as in the submission
    archive built from the frozen commit, the record's presence is enough.
    """
    if not record.exists():
        return False
    if not (repo_root / ".git").exists():
        return True
    name = record.resolve().relative_to(repo_root.resolve()).as_posix()

    def git_ok(*args: str) -> bool:
        return subprocess.run(["git", *args], cwd=repo_root, capture_output=True).returncode == 0

    return (
        git_ok("rev-parse", "--quiet", "--verify", f"refs/tags/{FREEZE_TAG}")
        and git_ok("cat-file", "-e", f"{FREEZE_TAG}:{name}")
        and git_ok("diff", "--quiet", FREEZE_TAG, "--", name)
    )


def load_cmu(
    path: Path = CMU_PATH,
    include_eval: bool = False,
    freeze_record: Path = FREEZE_RECORD,
    repo_root: Path = REPO_ROOT,
) -> pd.DataFrame:
    """Return the CMU attempts of development subjects (all subjects once frozen).

    Raises:
        EvalLockedError: ``include_eval`` is set and the freeze record is not frozen.
        SchemaError: the file's layout differs from the published benchmark.

    """
    if include_eval and not freeze_is_committed(freeze_record, repo_root):
        raise EvalLockedError(
            f"Evaluation subjects are locked until {freeze_record} is committed and tagged "
            f"{FREEZE_TAG} (decision 004)."
        )
    table = pd.read_csv(path, dtype={"subject": str})
    validate(table)
    if include_eval:
        return table
    development, _ = split_subjects(table["subject"].unique())
    return table[table["subject"].isin(development)].reset_index(drop=True)
