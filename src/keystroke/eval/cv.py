"""Development cross-validation: repeated two-fold, 17/17 subject halves (decision 001, A).

Each repetition shuffles the 34 development subjects with a seeded generator and cuts them
into two halves of 17. Each half is validated once, with the other half for training, so
5 repetitions give 10 folds. A validation half mirrors the evaluation set: 17 subjects,
the only impostors for each other, never used for training, cohorts or statistics.

The halves are generated once and committed to ``configs/dev_cv_splits.json``, so every
experiment reads the same ten folds even if numpy's random streams change.
Run ``python -m keystroke.eval.cv`` to (re)write the file.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from keystroke.paths import REPO_ROOT

SPLITS_PATH = REPO_ROOT / "configs" / "dev_cv_splits.json"
N_REPEATS = 5
CV_SEED = 2026  # fixed before any result was seen

Halves = list[tuple[list[str], list[str]]]


@dataclass(frozen=True)
class Fold:
    """One validation half: ``val`` plays the evaluation subjects, ``train`` the rest."""

    repeat: int
    half: int
    train: list[str]
    val: list[str]


def make_halves(subjects: list[str], n_repeats: int = N_REPEATS, seed: int = CV_SEED) -> Halves:
    """Return ``n_repeats`` seeded partitions of ``subjects`` into two equal, sorted halves.

    Raises:
        ValueError: duplicated IDs, or an odd number of subjects.

    """
    ordered = sorted(subjects)
    if len(set(ordered)) != len(ordered) or len(ordered) % 2:
        raise ValueError("Need an even number of unique subject IDs.")
    rng = np.random.default_rng(seed)
    size = len(ordered) // 2
    halves = []
    for _ in range(n_repeats):
        shuffled = [ordered[i] for i in rng.permutation(len(ordered))]
        halves.append((sorted(shuffled[:size]), sorted(shuffled[size:])))
    return halves


def folds(halves: Halves) -> list[Fold]:
    """Expand each repetition into its two folds, each half validated once."""
    result = []
    for repeat, (first, second) in enumerate(halves):
        result.append(Fold(repeat=repeat, half=0, train=second, val=first))
        result.append(Fold(repeat=repeat, half=1, train=first, val=second))
    return result


def save_halves(path: Path, halves: Halves, seed: int) -> None:
    """Write the halves and the seed that produced them as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # One half per line, so a diff of the file shows which subjects moved.
    lines = [f"  [{json.dumps(first)},\n   {json.dumps(second)}]" for first, second in halves]
    path.write_text(f'{{"seed": {seed}, "halves": [\n' + ",\n".join(lines) + "\n]}\n")


def load_halves(path: Path, development: list[str]) -> Halves:
    """Read stored halves and check each repetition covers exactly ``development``.

    This is the lockbox's second lock: a stored file that names anyone outside the
    development subjects (for instance an evaluation subject) is refused.

    Raises:
        ValueError: a repetition does not partition ``development`` into two equal halves.

    """
    record = json.loads(path.read_text())
    halves = [(list(first), list(second)) for first, second in record["halves"]]
    expected = sorted(development)
    for first, second in halves:
        if sorted(first + second) != expected or set(first) & set(second):
            raise ValueError(f"{path} does not partition the development subjects.")
        if len(first) != len(second):
            raise ValueError(f"{path} has halves of unequal size ({len(first)}/{len(second)}).")
    return halves


def main() -> None:
    """Write the committed halves from the development subjects of the CMU file."""
    from keystroke.data.cmu import load_cmu

    development = sorted(load_cmu()["subject"].unique())
    save_halves(SPLITS_PATH, make_halves(development), seed=CV_SEED)
    print(f"Wrote {SPLITS_PATH}: {N_REPEATS} repeats of 17/17 over {len(development)} subjects")


if __name__ == "__main__":
    main()
