"""10-keystroke windows: the unit every encoder reads, for CMU and external data alike.

Decision 008, item 4: a CMU attempt without Enter is 10 keystrokes, so an external window is 10
consecutive keystrokes inside one segment. Windows are cut from the start of each segment without
overlap; a segment shorter than 10 gives none. A window reads its 10 holds and the 9 flights
between its own keys: the first keystroke's flight looks back at a key outside the window (or
is NaN at a segment start), so it is dropped, as a CMU attempt has no flight into its first key.

Each keystroke also carries its physical key, as an index into the fixed ``KEY_VOCAB``, and one
bit saying whether it was typed shifted (decision 008, item 8). Missing timings stay NaN; the
encoder's input path decides what to do with them (item 5).

Aalto users whose holds sit on an 8 ms clock grid are excluded from training (item 3).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from keystroke.data.cmu_keystrokes import cmu_to_keystrokes
from keystroke.data.keystrokes import KEYSTROKE_COLUMNS, SHIFTED_SYMBOLS
from keystroke.paths import REPO_ROOT

WINDOW = 10
KEY_VOCAB = [
    *"abcdefghijklmnopqrstuvwxyz",
    *"0123456789",
    *sorted(set(SHIFTED_SYMBOLS.values()) - set("0123456789")),
    "Space",
    "Enter",
    "UNK",
]
KEY_INDEX = {key: i for i, key in enumerate(KEY_VOCAB)}
GRID_MS = 8
GRID_SHARE = 0.9  # decision 008, item 3: more than 90% of holds on the grid
PROCESSED = REPO_ROOT / "data" / "processed"


@dataclass(frozen=True)
class Windows:
    """``n`` windows: who typed each, in which unit, and its keys, shift bits and timings."""

    subject: np.ndarray  # (n,) str
    unit: np.ndarray  # (n,) str; a sentence (Aalto), session (CA-159) or attempt (CMU)
    key: np.ndarray  # (n, 10) int, index into KEY_VOCAB
    shifted: np.ndarray  # (n, 10) bool
    hold: np.ndarray  # (n, 10) float seconds, NaN = missing
    flight: np.ndarray  # (n, 9) float seconds, NaN = missing

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.subject)

    def take(self, index: np.ndarray) -> "Windows":
        """Return the windows at ``index``, every field in step."""
        return Windows(*(field[index] for field in self._fields()))

    def _fields(self) -> tuple[np.ndarray, ...]:
        return self.subject, self.unit, self.key, self.shifted, self.hold, self.flight


def concat_windows(parts: Sequence[Windows]) -> Windows:
    """Lay ``parts`` end to end, every field in step (e.g. Aalto then CA-159 for arm A3)."""
    columns = zip(*(w._fields() for w in parts), strict=True)
    return Windows(*(np.concatenate(fields) for fields in columns))


def keep_users(windows: Windows, users: Sequence[str]) -> Windows:
    """Return only the windows of ``users``, in their original order (decision 014's dose points).

    Raises:
        ValueError: a user in ``users`` has no window.

    """
    missing = sorted(set(users) - set(windows.subject))
    if missing:
        raise ValueError(f"Users without windows: {missing[:5]}.")
    return windows.take(np.flatnonzero(np.isin(windows.subject, list(users))))


def make_windows(frame: pd.DataFrame) -> Windows:
    """Cut non-overlapping 10-keystroke windows from every segment of a keystroke table.

    ``frame`` has ``KEYSTROKE_COLUMNS``. Segments keep the order in which they first appear;
    keystrokes inside a segment are ordered by ``idx``.

    Raises:
        ValueError: a key is not in ``KEY_VOCAB``.

    """
    unknown = set(frame["key"]) - set(KEY_VOCAB)
    if unknown:
        raise ValueError(f"Keys outside the vocabulary: {sorted(unknown)}")
    segment_id = pd.factorize(
        pd.MultiIndex.from_frame(frame[["subject", "unit", "segment"]].astype(str))
    )[0]
    order = np.lexsort((frame["idx"].to_numpy(), segment_id))
    frame = frame.iloc[order]
    segment_id = segment_id[order]

    starts = np.r_[0, np.flatnonzero(np.diff(segment_id)) + 1]
    lengths = np.diff(np.r_[starts, len(frame)])
    position = np.arange(len(frame)) - np.repeat(starts, lengths)
    usable = np.repeat(lengths // WINDOW * WINDOW, lengths)
    rows = frame[position < usable]

    def block(column: str) -> np.ndarray:
        return rows[column].to_numpy().reshape(-1, WINDOW)

    return Windows(
        subject=block("subject")[:, 0].astype(str),
        unit=block("unit")[:, 0].astype(str),
        key=np.vectorize(KEY_INDEX.__getitem__, otypes=[np.int64])(block("key")),
        shifted=block("shifted").astype(bool),
        hold=block("hold").astype(float),
        flight=block("flight").astype(float)[:, 1:],
    )


def on_clock_grid(frame: pd.DataFrame) -> set[str]:
    """Subjects with more than 90% of their holds, in whole ms, divisible by 8."""
    ms = (frame["hold"].dropna() * 1000).round().astype(int)
    share = (ms % GRID_MS == 0).groupby(frame.loc[ms.index, "subject"]).mean()
    return set(share.index[share > GRID_SHARE])


def cmu_windows(table: pd.DataFrame) -> Windows:
    """One window per CMU attempt (Enter removed), in the table's row order."""
    keystrokes = cmu_to_keystrokes(table)
    windows = make_windows(keystrokes[keystrokes["key"] != "Enter"])
    if len(windows) != len(table):
        raise ValueError("Every CMU attempt must give exactly one window.")
    return windows


def external_windows(source: str, split: str = "train") -> tuple[Windows, dict[str, int]]:
    """Windows of one external source's ``split`` users, after the clock-grid filter.

    Returns the windows and a log of what was kept and removed, for the experiment record.
    """
    frame = pd.read_parquet(PROCESSED / f"{source}.parquet")
    frame = frame[frame["split"] == split][KEYSTROKE_COLUMNS]
    grid = on_clock_grid(frame)
    frame = frame[~frame["subject"].isin(grid)]
    windows = make_windows(frame)
    log = {
        "users": int(frame["subject"].nunique()),
        "removed_on_clock_grid": len(grid),
        "windows": len(windows),
    }
    return windows, log


def shuffle_persons(windows: Windows, seed: int) -> Windows:
    """Give every unit the person label of another unit: identity destroyed, units kept whole.

    Decision 013 (decision 007's shuffled-label control): one random permutation of the per-unit
    person labels, so each label covers as many units as before. Units are renamed
    ``person/unit`` after their real person, so units that share a name across persons (CA-159
    sessions) do not merge. Timings, keys and order are unchanged.
    """
    unit = np.char.add(np.char.add(windows.subject.astype(str), "/"), windows.unit.astype(str))
    names, first, inverse = np.unique(unit, return_index=True, return_inverse=True)
    labels = windows.subject[first]
    shuffled = labels[np.random.default_rng(seed).permutation(len(names))]
    return Windows(
        shuffled[inverse], unit, windows.key, windows.shifted, windows.hold, windows.flight
    )
