"""Seeded selection of external participants and their subject-disjoint train/val split.

The chosen IDs and their split are written to ``data/<source>_user_ids.txt`` and committed
(the raw data is not), so the exact training population can be rebuilt from the download.
IDs are sorted as strings before the seeded shuffle, so the result does not depend on the
order the archive lists them in.
"""

from pathlib import Path

import numpy as np


def select_and_split(
    ids: list[str], n: int | None, val_fraction: float, seed: int
) -> dict[str, str]:
    """Draw ``n`` IDs (all if None) and label a ``val_fraction`` of them "val", rest "train"."""
    population = sorted(set(ids))
    if n is not None and n > len(population):
        raise ValueError(f"Asked for {n} participants, only {len(population)} are eligible")
    order = np.random.default_rng(seed).permutation(len(population))
    chosen = [population[i] for i in order[: n if n is not None else len(population)]]
    n_val = round(len(chosen) * val_fraction)
    return {pid: ("val" if i < n_val else "train") for i, pid in enumerate(chosen)}


def write_split(path: Path, split: dict[str, str], header: str, overwrite: bool = False) -> None:
    """Write ``id<TAB>split`` lines sorted by ID, after a ``#`` header saying how they were made.

    The file is a committed record. A different split (e.g. from a small cost run) is
    refused unless ``overwrite`` is set, so it cannot replace the record by accident.

    Raises:
        FileExistsError: ``path`` holds a different split and ``overwrite`` is False.

    """
    if path.exists() and not overwrite and read_split(path) != split:
        raise FileExistsError(f"{path} holds a different selection; pass overwrite to replace it")
    lines = [header] + [f"{pid}\t{split[pid]}" for pid in sorted(split)]
    path.write_text("\n".join(lines) + "\n")


def read_split(path: Path) -> dict[str, str]:
    """Read a file written by ``write_split``."""
    rows = [line.split("\t") for line in path.read_text().splitlines() if not line.startswith("#")]
    return {pid: split for pid, split in rows}
