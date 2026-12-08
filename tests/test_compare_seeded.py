"""Decision 007's seed rules on top of decision 002 (used by decision 009's K experiment)."""

import pytest
from test_compare import fold_metrics

from keystroke.eval.compare import compare_seeded, seed_sd

REF = {s: fold_metrics([0.85] * 10) for s in range(3)}


def test_consistent_gain_on_every_seed_is_real():
    cand = {s: fold_metrics([0.87] * 10) for s in range(3)}
    result = compare_seeded(cand, REF, sd_seed=0.001)
    assert result.verdict == "real"
    assert result.mean_difference == pytest.approx(0.02)
    assert result.folds_positive == 10
    assert result.seeds_positive == 3


def test_threshold_rises_with_seed_noise():
    cand = {s: fold_metrics([0.865] * 10) for s in range(3)}
    assert compare_seeded(cand, REF, sd_seed=0.001).verdict == "real"  # 0.015 > 0.011
    result = compare_seeded(cand, REF, sd_seed=0.006)  # threshold 0.018
    assert result.threshold == pytest.approx(0.018)
    assert result.verdict == "inconclusive"


def test_one_seed_pairing_with_a_negative_mean_blocks_a_real_call():
    cand = {
        0: fold_metrics([0.90] * 10),
        1: fold_metrics([0.90] * 10),
        2: fold_metrics([0.84] * 10),
    }
    result = compare_seeded(cand, REF, sd_seed=0.001)
    assert result.mean_difference == pytest.approx(0.03)
    assert result.seeds_positive == 2
    assert result.verdict == "inconclusive"


def test_guardrail_still_vetoes():
    cand = {s: fold_metrics([0.87] * 10, eer=0.21) for s in range(3)}
    assert compare_seeded(cand, REF, sd_seed=0.001).verdict == "rejected by guardrail"


def test_arms_must_share_a_seed():
    with pytest.raises(ValueError, match="seed"):
        compare_seeded({7: REF[0]}, REF, sd_seed=0.0)


def test_unequal_seed_sets_compare_the_seed_means():
    # Decision 012, item 4: A3 (3 seeds) mean minus A0 (5 seeds) mean, per fold.
    ref = {100 + i: fold_metrics([v] * 10) for i, v in enumerate([0.85, 0.85, 0.85, 0.86, 0.84])}
    cand = {100 + i: fold_metrics([v] * 10) for i, v in enumerate([0.87, 0.88, 0.89])}
    result = compare_seeded(cand, ref, sd_seed=0.001)
    assert result.mean_difference == pytest.approx(0.03)
    assert result.per_k[10] == pytest.approx(0.03)
    assert result.n_seeds == 3
    assert result.seeds_positive == 3
    assert result.verdict == "real"


def test_pairings_are_checked_on_the_shared_seeds_only():
    ref = {100 + i: fold_metrics([v] * 10) for i, v in enumerate([0.85, 0.85, 0.85, 0.95, 0.85])}
    cand = {100: fold_metrics([0.90] * 10), 101: fold_metrics([0.90] * 10)}
    cand[102] = fold_metrics([0.84] * 10)  # below its own pair (0.85)
    result = compare_seeded(cand, ref, sd_seed=0.001)
    assert result.mean_difference == pytest.approx(0.88 - 0.87)
    assert result.seeds_positive == 2
    assert result.n_seeds == 3
    assert result.verdict == "inconclusive"


def test_seed_sd_is_the_spread_of_ten_fold_means():
    runs = {
        0: fold_metrics([0.84] * 10),
        1: fold_metrics([0.85] * 10),
        2: fold_metrics([0.86] * 10),
    }
    assert seed_sd(runs) == pytest.approx(0.01)


def test_every_seed_must_cover_the_same_folds_and_enrolment_sizes():
    short = fold_metrics([0.87] * 10)
    short = short[~((short["repeat"] == 0) & (short["half"] == 0))]  # one fold missing
    cand = {0: short, 1: fold_metrics([0.87] * 10), 2: fold_metrics([0.87] * 10)}
    with pytest.raises(ValueError, match="folds"):
        compare_seeded(cand, REF, sd_seed=0.001)


def test_seed_sd_refuses_a_single_seed():
    with pytest.raises(ValueError, match="two seeds"):
        seed_sd({0: fold_metrics([0.84] * 10)})
