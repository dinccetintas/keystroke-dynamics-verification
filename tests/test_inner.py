"""The inner tuning split of decisions 007 and 010."""

import json

import pytest

from keystroke.data.download import CMU_PATH
from keystroke.eval.cv import Fold
from keystroke.eval.inner import INNER_PATH, load_inner, make_inner, save_inner

OUTER = Fold(
    repeat=0,
    half=0,
    train=[f"s{i:03d}" for i in range(17)],
    val=[f"v{i:03d}" for i in range(17)],
)


def test_inner_split_is_12_train_and_5_val_from_the_outer_training_half():
    inner = make_inner(OUTER)
    assert len(inner.train) == 12 and len(inner.val) == 5
    assert sorted(inner.train + inner.val) == sorted(OUTER.train)
    assert not set(inner.train + inner.val) & set(OUTER.val)


def test_inner_split_is_seeded_and_ignores_input_order():
    shuffled = Fold(repeat=0, half=0, train=OUTER.train[::-1], val=OUTER.val)
    assert make_inner(OUTER) == make_inner(shuffled)
    assert make_inner(OUTER, seed=1) != make_inner(OUTER)


def test_saved_inner_split_round_trips(tmp_path):
    path = tmp_path / "inner.json"
    save_inner(path, make_inner(OUTER))
    assert load_inner(path, OUTER) == make_inner(OUTER)


def test_a_stored_inner_split_outside_the_outer_training_half_is_refused(tmp_path):
    path = tmp_path / "inner.json"
    inner = make_inner(OUTER)
    record = {"seed": 2027, "train": inner.train, "val": [*inner.val[:-1], OUTER.val[0]]}
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="training half"):
        load_inner(path, OUTER)


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_committed_inner_split_matches_the_rule():
    from keystroke.data.cmu import load_cmu
    from keystroke.eval.cv import SPLITS_PATH, folds, load_halves
    from keystroke.eval.inner import tuning_fold

    if not INNER_PATH.exists():
        pytest.skip("inner split not written yet")
    outer = tuning_fold(folds(load_halves(SPLITS_PATH, sorted(load_cmu()["subject"].unique()))))
    assert load_inner(INNER_PATH, outer) == make_inner(outer)
