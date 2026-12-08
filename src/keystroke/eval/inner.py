"""The inner split used to tune the encoder (decisions 007 and 010).

Tuning happens on the tuning fold only (repetition 0, half 0): its 17 training subjects are
sorted as strings, shuffled with ``default_rng(2027)``, and cut into 12 inner-training and
5 inner-validation subjects. The outer fold's validation subjects never take part. The split
is written once to ``configs/inner_split.json`` and committed before any grid run; the loader
refuses a stored split that names anyone outside the tuning fold's training half.
Run ``python -m keystroke.eval.inner`` to (re)write the file.
"""

import json
from pathlib import Path

import numpy as np

from keystroke.eval.cv import Fold
from keystroke.paths import REPO_ROOT

INNER_PATH = REPO_ROOT / "configs" / "inner_split.json"
INNER_SEED = 2027  # decision 010
N_INNER_VAL = 5
TUNING = (0, 0)  # (repeat, half), decision 007


def tuning_fold(fold_list: list[Fold]) -> Fold:
    """Return the tuning fold (repetition 0, half 0)."""
    return next(f for f in fold_list if (f.repeat, f.half) == TUNING)


def make_inner(outer: Fold, n_val: int = N_INNER_VAL, seed: int = INNER_SEED) -> Fold:
    """Split ``outer.train`` into inner training and validation subjects (sorted)."""
    ordered = sorted(outer.train)
    shuffled = [ordered[i] for i in np.random.default_rng(seed).permutation(len(ordered))]
    cut = len(ordered) - n_val
    return Fold(
        repeat=outer.repeat,
        half=outer.half,
        train=sorted(shuffled[:cut]),
        val=sorted(shuffled[cut:]),
    )


def save_inner(path: Path, inner: Fold, seed: int = INNER_SEED) -> None:
    """Write the inner split and its seed as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"seed": seed, "train": inner.train, "val": inner.val}
    path.write_text(json.dumps(record, indent=1) + "\n")


def load_inner(path: Path, outer: Fold) -> Fold:
    """Read the stored inner split and check it partitions ``outer.train``.

    Raises:
        ValueError: the stored split names a subject outside the outer training half.

    """
    record = json.loads(path.read_text())
    train, val = list(record["train"]), list(record["val"])
    if sorted(train + val) != sorted(outer.train) or set(train) & set(val):
        raise ValueError(f"{path} does not partition the tuning fold's training half.")
    return Fold(repeat=outer.repeat, half=outer.half, train=train, val=val)


def main() -> None:
    """Write the committed inner split from the tuning fold."""
    from keystroke.data.cmu import load_cmu
    from keystroke.eval.cv import SPLITS_PATH, folds, load_halves

    outer = tuning_fold(folds(load_halves(SPLITS_PATH, sorted(load_cmu()["subject"].unique()))))
    save_inner(INNER_PATH, make_inner(outer))
    print(f"Wrote {INNER_PATH}: 12 / 5 of the tuning fold's 17 training subjects")


if __name__ == "__main__":
    main()
