"""Tests for the fixed subject split: string order, numbered from 0, position % 3 == 2 is eval."""

import csv

import pytest

from keystroke.data.download import CMU_PATH
from keystroke.data.splits import split_subjects

# Decision 001, section 1: derived from the published CSV, recorded before any code existed.
EVAL_IDS = (
    "s004 s008 s012 s016 s019 s022 s026 s029 s032 s035 s038 s041 s044 s048 s051 s054 s057".split()
)


def test_every_third_position_from_index_two_is_eval():
    dev, eval_ = split_subjects(["a", "b", "c", "d", "e", "f", "g"])

    assert eval_ == ["c", "f"]
    assert dev == ["a", "b", "d", "e", "g"]


def test_order_is_string_order_not_numeric_or_input_order():
    # As strings "s10" < "s2" < "s9"; numerically it would be s2, s9, s10.
    dev, eval_ = split_subjects(["s9", "s10", "s2"])

    assert eval_ == ["s9"]
    assert dev == ["s10", "s2"]


def test_duplicate_ids_are_rejected():
    """Duplicates would shift every later position, so they are an error, not something to drop."""
    with pytest.raises(ValueError):
        split_subjects(["s002", "s003", "s002"])


def test_split_is_a_partition():
    ids = [f"s{i:03d}" for i in range(2, 60)]

    dev, eval_ = split_subjects(ids)

    assert set(dev).isdisjoint(eval_)
    assert sorted(dev + eval_) == sorted(ids)


@pytest.mark.skipif(not CMU_PATH.exists(), reason="CMU file not downloaded (make data)")
def test_real_cmu_ids_give_the_recorded_eval_list():
    with CMU_PATH.open(newline="") as handle:
        ids = {row["subject"] for row in csv.DictReader(handle)}

    dev, eval_ = split_subjects(ids)

    assert len(ids) == 51
    assert eval_ == EVAL_IDS
    assert len(dev) == 34
    # The brief's example rows use s004 and s008 as evaluation subjects.
    assert {"s004", "s008"} <= set(eval_)
