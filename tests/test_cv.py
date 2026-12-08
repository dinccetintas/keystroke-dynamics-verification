"""Tests for development cross-validation halves (decision 001, option A)."""

import json

import pytest

from keystroke.data.download import CMU_PATH
from keystroke.eval.cv import (
    SPLITS_PATH,
    Fold,
    folds,
    load_halves,
    make_halves,
    save_halves,
)

DEV = [f"d{i:02d}" for i in range(34)]


def test_each_repeat_is_two_disjoint_halves_of_17_covering_everyone():
    halves = make_halves(DEV, n_repeats=5, seed=1)

    assert len(halves) == 5
    for first, second in halves:
        assert len(first) == len(second) == 17
        assert not set(first) & set(second)
        assert sorted(first + second) == DEV


def test_ten_folds_and_everyone_is_validated_once_per_repeat():
    fold_list = folds(make_halves(DEV, n_repeats=5, seed=1))

    assert len(fold_list) == 10
    for repeat in range(5):
        in_repeat = [f for f in fold_list if f.repeat == repeat]
        validated = sorted(s for f in in_repeat for s in f.val)
        assert validated == DEV
        for f in in_repeat:
            assert sorted(f.train + f.val) == DEV
            assert not set(f.train) & set(f.val)


def test_same_seed_same_halves_and_repeats_differ():
    halves = make_halves(DEV, n_repeats=5, seed=1)

    assert halves == make_halves(DEV, n_repeats=5, seed=1)
    partitions = {frozenset([frozenset(a), frozenset(b)]) for a, b in halves}
    assert len(partitions) == 5


def test_input_order_does_not_matter():
    assert make_halves(DEV, 5, seed=1) == make_halves(list(reversed(DEV)), 5, seed=1)


def test_odd_or_duplicated_ids_are_rejected():
    with pytest.raises(ValueError):
        make_halves(DEV[:33], 5, seed=1)
    with pytest.raises(ValueError):
        make_halves(DEV[:33] + [DEV[0]], 5, seed=1)


def test_saved_halves_round_trip(tmp_path):
    path = tmp_path / "splits.json"
    halves = make_halves(DEV, 5, seed=1)

    save_halves(path, halves, seed=1)

    assert load_halves(path, DEV) == halves
    assert json.loads(path.read_text())["seed"] == 1


def test_stored_halves_must_cover_exactly_the_development_subjects(tmp_path):
    """Second lock: a stored file naming anyone outside the development set is refused."""
    path = tmp_path / "splits.json"
    other = DEV[:-1] + ["s004"]
    save_halves(path, make_halves(other, 5, seed=1), seed=1)

    with pytest.raises(ValueError):
        load_halves(path, DEV)


def test_fold_is_a_plain_record():
    fold = Fold(repeat=0, half=1, train=["a"], val=["b"])

    assert (fold.repeat, fold.half, fold.train, fold.val) == (0, 1, ["a"], ["b"])


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_committed_splits_match_the_development_subjects():
    from keystroke.data.cmu import load_cmu

    dev = sorted(load_cmu()["subject"].unique())
    halves = load_halves(SPLITS_PATH, dev)
    seed = json.loads(SPLITS_PATH.read_text())["seed"]

    assert halves == make_halves(dev, 5, seed=seed)


def test_stored_halves_of_unequal_size_are_refused(tmp_path):
    path = tmp_path / "splits.json"
    halves = make_halves(DEV, 5, seed=1)
    first, second = halves[0]
    halves[0] = (first + second[:1], second[1:])  # 18 / 16, still a partition
    save_halves(path, halves, seed=1)

    with pytest.raises(ValueError):
        load_halves(path, DEV)


def test_splits_path_does_not_depend_on_the_working_directory():
    assert SPLITS_PATH.is_absolute()
