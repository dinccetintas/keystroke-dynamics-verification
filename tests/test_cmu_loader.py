"""Tests for the CMU loader: schema checks and the evaluation lockbox.

Most tests use a synthetic file with the real layout (51 subjects x 8 sessions x 50 reps,
same 34 columns), so they need neither the network nor the real data.
"""

import subprocess

import numpy as np
import pandas as pd
import pytest

from keystroke.data.cmu import (
    COLUMNS,
    FREEZE_RECORD,
    REPO_ROOT,
    TIMING_COLUMNS,
    EvalLockedError,
    SchemaError,
    freeze_is_committed,
    load_cmu,
)
from keystroke.data.download import CMU_PATH
from keystroke.data.splits import split_subjects

SUBJECTS = [f"s{i:03d}" for i in range(2, 53)]  # 51 synthetic IDs
DEV, EVAL = split_subjects(SUBJECTS)


def synthetic_table():
    rows = [(s, session, rep) for s in SUBJECTS for session in range(1, 9) for rep in range(1, 51)]
    table = pd.DataFrame(rows, columns=["subject", "sessionIndex", "rep"])
    rng = np.random.default_rng(0)
    timings = pd.DataFrame(
        rng.uniform(0.05, 0.5, (len(table), len(TIMING_COLUMNS))), columns=TIMING_COLUMNS
    )
    return pd.concat([table, timings], axis=1)


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "cmu.csv"
    synthetic_table().to_csv(path, index=False)
    return path


def write(tmp_path, table):
    path = tmp_path / "broken.csv"
    table.to_csv(path, index=False)
    return path


def test_column_list_has_three_ids_and_31_timings():
    assert len(COLUMNS) == 34
    assert COLUMNS[:4] == ["subject", "sessionIndex", "rep", "H.period"]
    assert COLUMNS[-1] == "H.Return"


def test_default_returns_development_subjects_only(csv_path, tmp_path):
    data = load_cmu(csv_path, freeze_record=tmp_path / "absent.yaml")

    assert sorted(data["subject"].unique()) == DEV
    assert len(data) == len(DEV) * 400
    assert list(data.columns) == COLUMNS


def test_eval_subjects_are_locked_without_a_freeze_record(csv_path, tmp_path):
    with pytest.raises(EvalLockedError):
        load_cmu(csv_path, include_eval=True, freeze_record=tmp_path / "absent.yaml")


def test_eval_subjects_load_once_the_freeze_record_exists(csv_path, tmp_path):
    freeze = tmp_path / "eval_freeze.yaml"
    freeze.write_text("frozen: true\n")

    data = load_cmu(csv_path, include_eval=True, freeze_record=freeze, repo_root=tmp_path)

    assert sorted(data["subject"].unique()) == SUBJECTS


def test_wrong_column_order_is_rejected(tmp_path):
    table = synthetic_table()
    swapped = COLUMNS[:3] + [COLUMNS[4], COLUMNS[3]] + COLUMNS[5:]

    with pytest.raises(SchemaError):
        load_cmu(write(tmp_path, table[swapped]), freeze_record=tmp_path / "absent.yaml")


def test_missing_attempt_is_rejected(tmp_path):
    table = synthetic_table().drop(index=5)

    with pytest.raises(SchemaError):
        load_cmu(write(tmp_path, table), freeze_record=tmp_path / "absent.yaml")


def test_duplicated_attempt_is_rejected_even_when_row_count_is_right(tmp_path):
    table = synthetic_table()
    table.loc[1, "rep"] = 1  # session 1 now has rep 1 twice and no rep 2: still 400 rows

    with pytest.raises(SchemaError):
        load_cmu(write(tmp_path, table), freeze_record=tmp_path / "absent.yaml")


def test_wrong_subject_count_is_rejected(tmp_path):
    """A missing subject would shift the split, so the loader insists on 51."""
    table = synthetic_table()
    table = table[table["subject"] != SUBJECTS[-1]]

    with pytest.raises(SchemaError):
        load_cmu(write(tmp_path, table), freeze_record=tmp_path / "absent.yaml")


def test_missing_timing_is_rejected(tmp_path):
    table = synthetic_table()
    table.loc[10, "H.t"] = np.nan

    with pytest.raises(SchemaError):
        load_cmu(write(tmp_path, table), freeze_record=tmp_path / "absent.yaml")


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_real_file_loads_34_development_subjects(tmp_path):
    header = CMU_PATH.open().readline().strip().split(",")

    data = load_cmu(CMU_PATH, freeze_record=tmp_path / "absent.yaml")

    assert header == COLUMNS
    assert data["subject"].nunique() == 34
    assert len(data) == 34 * 400
    assert not set(data["subject"]) & {"s004", "s008"}


def test_locations_do_not_depend_on_the_working_directory():
    assert REPO_ROOT.is_absolute() and (REPO_ROOT / "pyproject.toml").exists()
    assert FREEZE_RECORD == REPO_ROOT / "configs" / "eval_freeze.yaml"


# Decision 004: inside a git checkout the freeze record must be committed and tagged.


def git(root, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "README").write_text("x\n")
    git(tmp_path, "add", "README")
    git(tmp_path, "commit", "-q", "-m", "start")
    return tmp_path


def write_record(root):
    record = root / "configs" / "eval_freeze.yaml"
    record.parent.mkdir(exist_ok=True)
    record.write_text("frozen: true\n")
    return record


def test_missing_record_is_locked(repo):
    assert not freeze_is_committed(repo / "configs" / "eval_freeze.yaml", repo)


def test_untracked_record_is_locked(repo):
    assert not freeze_is_committed(write_record(repo), repo)


def test_committed_but_untagged_record_is_locked(repo):
    record = write_record(repo)
    git(repo, "add", "configs")
    git(repo, "commit", "-q", "-m", "freeze")

    assert not freeze_is_committed(record, repo)


def test_committed_and_tagged_record_unlocks(repo):
    record = write_record(repo)
    git(repo, "add", "configs")
    git(repo, "commit", "-q", "-m", "freeze")
    git(repo, "tag", "pre-eval-freeze")

    assert freeze_is_committed(record, repo)


def test_record_edited_after_the_tag_is_locked(repo):
    record = write_record(repo)
    git(repo, "add", "configs")
    git(repo, "commit", "-q", "-m", "freeze")
    git(repo, "tag", "pre-eval-freeze")
    record.write_text("frozen: changed\n")

    assert not freeze_is_committed(record, repo)


def test_tag_on_a_commit_without_the_record_is_locked(repo):
    """A tag placed before the record was committed does not freeze anything."""
    git(repo, "tag", "pre-eval-freeze")
    record = write_record(repo)
    git(repo, "add", "configs")
    git(repo, "commit", "-q", "-m", "freeze")

    assert not freeze_is_committed(record, repo)


def test_outside_git_the_record_alone_unlocks(tmp_path):
    """The submission zip has no .git: the frozen archive itself is the record."""
    assert freeze_is_committed(write_record(tmp_path), tmp_path)


def test_loader_uses_the_git_rule(csv_path, repo):
    record = write_record(repo)  # present but not committed

    with pytest.raises(EvalLockedError):
        load_cmu(csv_path, include_eval=True, freeze_record=record, repo_root=repo)
