"""Convert CMU rows into the common keystroke representation, and back (decision 006).

A CMU row (one attempt) becomes one segment of 11 keystrokes: hold = ``H``, flight = ``UD``
(NaN for the first key), press time = running sum of ``DD`` from 0. ``Shift.r`` is the key
``r`` with ``shifted`` set, and ``Return`` is ``Enter``, so the vocabulary matches the
external sources. No parser rule is applied: the protocol scores every attempt as it is.

``keystrokes_to_cmu`` rebuilds the 31 features (DD = previous hold + flight); the round
trip is tested to 1e-9 s.
"""

import numpy as np
import pandas as pd

from keystroke.data.cmu import ID_COLUMNS, KEYS, TIMING_COLUMNS
from keystroke.data.keystrokes import KEYSTROKE_COLUMNS

# (CMU column name, canonical key, shifted)
CMU_KEYS = [
    (
        name,
        {"period": ".", "five": "5", "Shift.r": "r", "Return": "Enter"}.get(name, name),
        name == "Shift.r",
    )
    for name in KEYS
]


__all__ = ["CMU_KEYS", "KEYSTROKE_COLUMNS", "TIMING_COLUMNS", "cmu_to_keystrokes",
           "keystrokes_to_cmu"]  # fmt: skip


def cmu_to_keystrokes(rows: pd.DataFrame) -> pd.DataFrame:
    """Long table with one line per keystroke, 11 per CMU row, in ``KEYSTROKE_COLUMNS``.

    ``unit`` is ``"<sessionIndex>-<rep>"``, so (subject, unit) identifies the attempt.
    """
    n_rows, n_keys = len(rows), len(KEYS)
    holds = rows[[f"H.{name}" for name in KEYS]].to_numpy(dtype=float)
    pairs = list(zip(KEYS, KEYS[1:], strict=False))
    ud = rows[[f"UD.{a}.{b}" for a, b in pairs]].to_numpy(dtype=float)
    dd = rows[[f"DD.{a}.{b}" for a, b in pairs]].to_numpy(dtype=float)

    flights = np.column_stack([np.full(n_rows, np.nan), ud])
    t_press = np.column_stack([np.zeros(n_rows), np.cumsum(dd, axis=1)])
    units = rows["sessionIndex"].astype(str) + "-" + rows["rep"].astype(str)

    return pd.DataFrame(
        {
            "source": "cmu",
            "subject": np.repeat(rows["subject"].to_numpy(), n_keys),
            "session": np.repeat(rows["sessionIndex"].to_numpy(), n_keys),
            "unit": np.repeat(units.to_numpy(), n_keys),
            "segment": 0,
            "idx": np.tile(np.arange(n_keys), n_rows),
            "key": np.tile([key for _, key, _ in CMU_KEYS], n_rows),
            "shifted": np.tile([shifted for _, _, shifted in CMU_KEYS], n_rows),
            "hold": holds.ravel(),
            "flight": flights.ravel(),
            "t_press": t_press.ravel(),
        },
        columns=KEYSTROKE_COLUMNS,
    )


def keystrokes_to_cmu(keystrokes: pd.DataFrame) -> pd.DataFrame:
    """Inverse of ``cmu_to_keystrokes``: one CMU row per attempt, original column order."""
    n_keys = len(KEYS)
    if len(keystrokes) % n_keys:
        raise ValueError(f"Expected a multiple of {n_keys} keystrokes, got {len(keystrokes)}")
    holds = keystrokes["hold"].to_numpy(dtype=float).reshape(-1, n_keys)
    flights = keystrokes["flight"].to_numpy(dtype=float).reshape(-1, n_keys)[:, 1:]
    first = keystrokes.iloc[::n_keys]
    rep = first["unit"].str.split("-").str[1].astype(int).to_numpy()

    out = {"subject": first["subject"].to_numpy(), "sessionIndex": first["session"].to_numpy(),
           "rep": rep}  # fmt: skip
    for j, name in enumerate(KEYS):
        if j:
            prev = KEYS[j - 1]
            out[f"DD.{prev}.{name}"] = holds[:, j - 1] + flights[:, j - 1]
            out[f"UD.{prev}.{name}"] = flights[:, j - 1]
        out[f"H.{name}"] = holds[:, j]
    return pd.DataFrame(out)[ID_COLUMNS + TIMING_COLUMNS]
