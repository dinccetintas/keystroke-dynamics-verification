"""E1, the carried model: WCCN on the 19 encoder inputs, fitted on a fold's training half."""

import numpy as np
import pytest

from keystroke.data.cmu import TIMING_COLUMNS, load_cmu
from keystroke.data.download import CMU_PATH
from keystroke.eval.cv import SPLITS_PATH, folds, load_halves
from keystroke.eval.encoder_cv import fit_e1, training_rows
from keystroke.models.e1 import e1_inputs
from keystroke.models.impute import ConditionalMean, mean_fill
from keystroke.models.inputs import Standardiser, clip_timings, cmu_inputs
from keystroke.models.linear import fit_wccn

needs_cmu = pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
COLS = list(TIMING_COLUMNS)


@pytest.fixture(scope="module")
def table():
    return load_cmu()


@pytest.fixture(scope="module")
def fold(table):
    return folds(load_halves(SPLITS_PATH, sorted(table["subject"].unique())))[0]


def test_e1_inputs_are_the_clipped_holds_then_flights():
    rows = np.random.default_rng(0).uniform(-0.2, 6.0, size=(5, 31))
    hold, flight = clip_timings(*cmu_inputs(rows))
    np.testing.assert_array_equal(e1_inputs(rows), np.hstack([hold, flight]))
    assert e1_inputs(rows).shape == (5, 19)


@needs_cmu
@pytest.mark.parametrize("fill", ["mean", "conditional"])
def test_fit_e1_matches_the_chain_written_out(table, fold, fill):
    train = training_rows(table, fold)
    x = e1_inputs(train[COLS].to_numpy())
    position = Standardiser.fit(x)
    wccn = fit_wccn(position.apply(x), train["subject"].to_numpy())
    impute = mean_fill if fill == "mean" else ConditionalMean.fit(position.apply(x)).apply
    rows = table[COLS].to_numpy()[:200].copy()
    rows[::3, 2] = np.nan
    expected = wccn.apply(impute(position.apply(e1_inputs(rows))))
    np.testing.assert_array_equal(fit_e1(table, fold, fill)(rows), expected)


@needs_cmu
def test_validation_subjects_do_not_move_any_fitted_number(table, fold):
    before = fit_e1(table, fold, "conditional")
    changed = table.copy()
    val = changed["subject"].isin(fold.val)
    changed.loc[val, COLS] = changed.loc[val, COLS] * 3.0 + 1.0
    after = fit_e1(changed, fold, "conditional")
    for name in ("position", "wccn", "conditional"):
        for field, value in vars(getattr(before, name)).items():
            np.testing.assert_array_equal(value, vars(getattr(after, name))[field], err_msg=field)


def test_fit_e1_refuses_an_unknown_fill():
    with pytest.raises(ValueError, match="fill"):
        fit_e1(None, None, "median")
