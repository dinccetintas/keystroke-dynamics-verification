"""Tests for the frozen system's scoring path (plan Phase 3, steps 5 and 7)."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.eval.final import (
    check_checkpoints,
    check_record,
    code_changed_since_tag,
    file_sha256,
    read_freeze,
    score_encoder,
    score_system,
)
from keystroke.models.gru import GRUEncoder
from keystroke.models.train import TrainConfig

SUBJECTS = [f"s{i:03d}" for i in range(2, 8)]


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(5)
    rows = [
        {
            "subject": s,
            "sessionIndex": session,
            "rep": rep,
            **dict(
                zip(
                    TIMING_COLUMNS,
                    np.abs(rng.normal(0.1 + 0.01 * i, 0.03, len(TIMING_COLUMNS))),
                    strict=True,
                )
            ),
        }
        for i, s in enumerate(SUBJECTS)
        for session in range(1, 9)
        for rep in range(1, 51)
    ]
    return pd.DataFrame(rows)


def test_scored_subjects_may_not_train(table):
    with pytest.raises(ValueError, match="training"):
        score_system(table, SUBJECTS[:4], SUBJECTS[3:], "V0")


def test_scores_have_the_protocol_shape_for_both_models(table):
    train, group = SUBJECTS[:3], SUBJECTS[3:]
    result = score_system(table, train, group, "V0+z")
    for scores in (result.baseline, result.final):
        assert len(scores) == len(group) * 2 * (200 + (len(group) - 1) * 40)
        assert set(scores["subject"]) == set(group)
        assert set(scores["attempt_subject"]) <= set(group)


def test_read_freeze_refuses_a_record_without_required_fields(tmp_path):
    path = tmp_path / "eval_freeze.yaml"
    path.write_text(json.dumps({"final_verifier": "V0"}))
    with pytest.raises(ValueError, match="lacks"):
        read_freeze(path)


def _record(**changes):
    record = {
        "final_verifier": "V1b",
        "thresholds_verifier": "V1b",
        "thresholds": {"10": {"tpr0.95": -1.0, "tnr0.99": -0.5}},
        "bootstrap": {"n_boot": 10, "seed": 1},
        "robustness": {},
        "models": ["baseline", "final"],
    }
    record.update(changes)
    return record


def _thresholds_file(tmp_path, verifier="V1b", thresholds=None):
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps(
            {
                "verifier": verifier,
                "thresholds": thresholds or {"10": {"tpr0.95": -1.0, "tnr0.99": -0.5}},
            }
        )
    )
    return path


def test_check_record_accepts_a_consistent_record(tmp_path):
    check_record(_record(), _thresholds_file(tmp_path), eval_mode=True)


def test_check_record_refuses_thresholds_of_another_verifier(tmp_path):
    with pytest.raises(ValueError, match="thresholds"):
        check_record(_record(thresholds_verifier="V0"), _thresholds_file(tmp_path), False)
    with pytest.raises(ValueError, match="thresholds"):
        check_record(_record(), _thresholds_file(tmp_path, verifier="V0"), False)


def test_check_record_refuses_thresholds_that_differ_from_the_file(tmp_path):
    other = {"10": {"tpr0.95": -1.1, "tnr0.99": -0.5}}
    with pytest.raises(ValueError, match="thresholds"):
        check_record(_record(), _thresholds_file(tmp_path, thresholds=other), False)


def test_check_record_refuses_models_the_run_does_not_score(tmp_path):
    for models in (["baseline", "final", "A3"], ["final", "baseline"], ["baseline", "final", "A1"]):
        with pytest.raises(ValueError, match="models"):
            check_record(_record(models=models), _thresholds_file(tmp_path), False)


def test_check_record_accepts_both_model_options(tmp_path):
    check_record(_record(models=["baseline", "final"]), _thresholds_file(tmp_path), False)
    full = _record(models=["baseline", "final", "A0", "A3"], checkpoints={"a.pt": "0" * 64})
    check_record(full, _thresholds_file(tmp_path), False)


def test_score_encoder_refuses_a_scored_subject_in_training(table):
    config = TrainConfig(steps=2, lr=1e-3, p=2, k=2, seed=0)
    with pytest.raises(ValueError, match="training"):
        score_encoder(table, SUBJECTS[:4], SUBJECTS[3:], GRUEncoder, config)


def test_score_encoder_gives_protocol_scores_and_is_deterministic(table):
    train, group = SUBJECTS[:3], SUBJECTS[3:]
    config = TrainConfig(steps=2, lr=1e-3, p=2, k=2, seed=0)
    first = score_encoder(table, train, group, GRUEncoder, config)
    second = score_encoder(table, train, group, GRUEncoder, config)
    assert len(first) == len(group) * 2 * (200 + (len(group) - 1) * 40)
    assert set(first["attempt_subject"]) <= set(group)
    assert first["score"].equals(second["score"])


def test_check_record_refuses_a_draft_only_in_eval_mode(tmp_path):
    draft = _record(_status="DRAFT, not committed")
    check_record(draft, _thresholds_file(tmp_path), eval_mode=False)
    with pytest.raises(ValueError, match="draft"):
        check_record(draft, _thresholds_file(tmp_path), eval_mode=True)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_code_lock_detects_code_changed_after_the_tag(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "c")
    _git(tmp_path, "tag", "pre-eval-freeze")
    assert code_changed_since_tag(tmp_path) == []
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert code_changed_since_tag(tmp_path) == ["src/a.py"]


def test_code_lock_is_silent_outside_git(tmp_path):
    assert code_changed_since_tag(tmp_path) == []


def test_check_record_needs_checkpoint_hashes_for_a3(tmp_path):
    with pytest.raises(ValueError, match="checkpoints"):
        check_record(
            _record(models=["baseline", "final", "A0", "A3"]), _thresholds_file(tmp_path), False
        )
    check_record(
        _record(models=["baseline", "final", "A0", "A3"], checkpoints={"a.pt": "0" * 64}),
        _thresholds_file(tmp_path),
        False,
    )


def test_check_checkpoints_refuses_a_changed_or_missing_file(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"weights")
    good = {"a.pt": file_sha256(tmp_path / "a.pt")}
    check_checkpoints(good, tmp_path)
    (tmp_path / "a.pt").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="a.pt"):
        check_checkpoints(good, tmp_path)
    with pytest.raises(ValueError, match="b.pt"):
        check_checkpoints({"b.pt": "0" * 64}, tmp_path)
