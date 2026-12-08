"""Tests for decision 018's ladder: development-only context and the decision rules."""

import numpy as np
import pandas as pd
import pytest

from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.eval.compare import POOLED
from keystroke.verify.ladder import (
    BorderlineError,
    build_context,
    champion,
    choose_norm,
    cohort_templates,
    decide,
    raw_fit,
)

FOLDS = [(r, h) for r in range(5) for h in range(2)]


def metrics(auc_per_fold, eer=0.2, fnr=0.8):
    """Return a pooled metric table: ``auc_per_fold`` is one number or ten, the same for both k."""
    aucs = np.broadcast_to(np.asarray(auc_per_fold, dtype=float), (10,))
    rows = [
        {
            "repeat": r,
            "half": h,
            "enroll_k": k,
            "view": POOLED,
            "auc": a,
            "eer": eer,
            "fnr@tnr0.99": fnr,
        }
        for (r, h), a in zip(FOLDS, aucs, strict=True)
        for k in (10, 200)
    ]
    return pd.DataFrame(rows)


BASE = 0.90


def test_a_tie_keeps_the_incumbent_and_a_real_gain_replaces_it():
    m = {
        "V0": metrics(BASE),
        "V1a": metrics(BASE + 0.005),  # far below the border: tie
        "V1b": metrics(BASE + 0.02),  # real against V0
        "V2a": metrics(BASE + 0.021),  # tie against V1b
        "V2b": metrics(BASE - 0.01),
    }
    winner, steps = champion(m, {})
    assert winner == "V1b"
    assert [(s.candidate, s.reference) for s in steps] == [
        ("V1a", "V0"),
        ("V1b", "V0"),
        ("V2a", "V1b"),
        ("V2b", "V1b"),
    ]


def test_a_guardrail_rejection_does_not_win():
    m = {"V0": metrics(BASE), "V1a": metrics(BASE + 0.02, eer=0.21)}
    for name in ("V1b", "V2a", "V2b"):
        m[name] = metrics(BASE - 0.02)
    winner, steps = champion(m, {})
    assert steps[0].comparison.verdict == "rejected by guardrail"
    assert winner == "V0"


def test_a_difference_near_the_threshold_stops_the_call():
    m = {"V0": metrics(BASE), "V1a": metrics(BASE + 0.0095)}
    with pytest.raises(BorderlineError):
        decide(m, "V1a", "V0", {})


def test_an_aa_threshold_settles_a_borderline_comparison():
    m = {"V0": metrics(BASE), "V1a": metrics(BASE + 0.0095)}
    step = decide(m, "V1a", "V0", {"V1a|V0": 0.009})
    assert step.threshold == 0.009 and step.wins
    assert not decide(m, "V1a", "V0", {"V1a|V0": 0.012}).wins


def test_norm_rule_keeps_the_simplest_real_mode_unless_a_later_one_beats_it():
    m = {
        "W": metrics(BASE),
        "W+z": metrics(BASE + 0.02),
        "W+t": metrics(BASE + 0.025),  # real against W, a tie against W+z
        "W+s": metrics(BASE + 0.04),  # real against W and against W+z
    }
    chosen, steps = choose_norm(m, "W", {})
    assert chosen == "s"
    assert [(s.candidate, s.reference) for s in steps] == [
        ("W+z", "W"),
        ("W+t", "W"),
        ("W+t", "W+z"),
        ("W+s", "W"),
        ("W+s", "W+z"),
    ]


def test_norm_rule_returns_none_when_nothing_is_real():
    m = {"W": metrics(BASE), **{f"W+{x}": metrics(BASE - 0.01) for x in "zts"}}
    assert choose_norm(m, "W", {})[0] == "none"


# --- context: development-only, end to end ------------------------------------------------

SUBJECTS = ["s002", "s003", "s005", "s007", "s010", "s011"]
TRAIN, VAL = ["s002", "s003", "s005"], ["s007", "s010", "s011"]


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(1)
    rows = []
    for i, subject in enumerate(SUBJECTS):
        for session in range(1, 9):
            for rep in range(1, 51):
                timings = np.abs(rng.normal(0.1 + 0.01 * i, 0.03, len(TIMING_COLUMNS)))
                rows.append(
                    {
                        "subject": subject,
                        "sessionIndex": session,
                        "rep": rep,
                        **dict(zip(TIMING_COLUMNS, timings, strict=True)),
                    }
                )
    frame = pd.DataFrame(rows)
    # UD = DD - H must hold for real CMU rows; E1 reads holds and UD only, so random values do.
    return frame


def test_context_uses_training_subjects_only(table):
    ctx = build_context(table, TRAIN, VAL)
    assert {s for s, _ in ctx.cohort_enrolment} == set(TRAIN)
    assert set(ctx.background_subject) == set(TRAIN)
    assert len(ctx.cohort) == 3 * 40 and len(ctx.background) == 3 * 40


def test_context_refuses_a_validation_subject_in_training(table):
    with pytest.raises(ValueError, match="validation"):
        build_context(table, [*TRAIN, "s007"], VAL)


def test_context_is_unchanged_by_validation_subjects_data(table):
    """Changing every validation attempt must not change E1, cohort or background."""
    altered = table.copy()
    in_val = altered["subject"].isin(VAL)
    altered.loc[in_val, TIMING_COLUMNS] = altered.loc[in_val, TIMING_COLUMNS] * 3 + 1
    a, b = build_context(table, TRAIN, VAL), build_context(altered, TRAIN, VAL)
    np.testing.assert_array_equal(a.cohort, b.cohort)
    np.testing.assert_array_equal(a.background, b.background)
    np.testing.assert_array_equal(a.e1.wccn.matrix, b.e1.wccn.matrix)


def test_v3_cohort_templates_drop_their_own_subject_from_the_background(table, monkeypatch):
    import keystroke.verify.ladder as ladder

    seen = []
    original = ladder.two_class_fit

    def spy(background):
        seen.append(len(background))
        return original(background)

    monkeypatch.setattr(ladder, "two_class_fit", spy)
    ctx = build_context(table, TRAIN, VAL)
    templates = cohort_templates("V3", ctx)
    assert set(templates) == {10, 200} and all(len(v) == 3 for v in templates.values())
    assert seen == [80] * 6  # 2 k x 3 subjects, each without its own 40 rows
    ladder.base_fit("V3", ctx)
    assert seen[-1] == 120  # a target's background keeps every training subject


def test_every_arm_scores_raw_rows(table):
    ctx = build_context(table, TRAIN, VAL)
    rows = table[table["subject"] == "s007"][TIMING_COLUMNS].to_numpy()
    for name in ("V0", "V1a", "V1b", "V2a", "V2b", "V2c", "V3", "V0+z", "V3+t", "V2b+s"):
        template = raw_fit(name, ctx)(rows[:10])
        assert np.all(np.isfinite(template.score(rows[10:50])))
