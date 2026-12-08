"""Tests for the seeded, subject-disjoint selection and split of external participants.

External subjects are split into train and validation people so Part 2 can check, inside
each source, that an encoder separates people it never saw (decision 005, question 5).
"""

import pytest

from keystroke.data.external_split import read_split, select_and_split, write_split

IDS = [str(i) for i in range(1, 101)]


def test_same_seed_same_split_and_order_of_input_does_not_matter():
    a = select_and_split(IDS, n=50, val_fraction=0.2, seed=0)
    b = select_and_split(list(reversed(IDS)), n=50, val_fraction=0.2, seed=0)
    assert a == b


def test_sizes_and_disjointness():
    split = select_and_split(IDS, n=50, val_fraction=0.2, seed=1)
    train = {k for k, v in split.items() if v == "train"}
    val = {k for k, v in split.items() if v == "val"}
    assert len(train) == 40 and len(val) == 10 and not train & val
    assert set(split) <= set(IDS)


def test_n_none_takes_everyone_and_a_different_seed_changes_the_draw():
    assert len(select_and_split(IDS, n=None, val_fraction=0.2, seed=0)) == 100
    assert select_and_split(IDS, 50, 0.2, seed=0) != select_and_split(IDS, 50, 0.2, seed=1)


def test_n_larger_than_population_fails_loudly():
    with pytest.raises(ValueError):
        select_and_split(IDS, n=101, val_fraction=0.2, seed=0)


def test_round_trip_through_the_committed_file(tmp_path):
    split = select_and_split(IDS, n=10, val_fraction=0.3, seed=0)
    path = tmp_path / "aalto_user_ids.txt"
    write_split(path, split, header="# test")
    assert read_split(path) == split
    assert path.read_text().splitlines()[0] == "# test"


def test_a_different_split_is_not_written_over_the_committed_one(tmp_path):
    path = tmp_path / "ids.txt"
    first = select_and_split([str(i) for i in range(50)], 20, 0.2, seed=0)
    write_split(path, first, "# first")
    write_split(path, first, "# first")  # the same split may be written again
    smaller = select_and_split([str(i) for i in range(50)], 5, 0.2, seed=0)
    with pytest.raises(FileExistsError):
        write_split(path, smaller, "# cost run")
    assert read_split(path) == first
    write_split(path, smaller, "# cost run", overwrite=True)
    assert read_split(path) == smaller
