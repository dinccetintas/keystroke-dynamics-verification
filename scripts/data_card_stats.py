"""Compute the numbers the data cards quote, from the parsed tables and the parse reports.

Every number in ``docs/data_cards/*.md`` comes from this script's output
(``data/processed/data_card_stats.json``), not from hand counting. CMU statistics use
development subjects only (evaluation lock).

Usage: ``uv run python scripts/data_card_stats.py`` after ``scripts/parse_external.py``.
"""

import json
import zipfile

import numpy as np
import pandas as pd

from keystroke.data import aalto
from keystroke.data.cmu import load_cmu
from keystroke.data.cmu_keystrokes import cmu_to_keystrokes
from keystroke.data.download import DATA_ROOT, SOURCES
from keystroke.data.external_split import read_split

PROCESSED = DATA_ROOT / "processed"

WINDOW = 11  # CMU attempt length; Part 2 tunes the window, this is a reference point


def clock_grid(frame: pd.DataFrame) -> dict:
    """Share of subjects whose holds sit on a coarse grid (8 ms or coarser), from ms values."""
    ms = (frame["hold"].dropna() * 1000).round().astype(int)
    on_grid = (ms % 8 == 0).groupby(frame.loc[ms.index, "subject"]).mean()
    return {
        "subjects_with_90pct_holds_on_8ms_grid": int((on_grid > 0.9).sum()),
        "subjects": int(on_grid.size),
    }


def describe(frame: pd.DataFrame) -> dict:
    """Shape and timing statistics shared by all sources."""
    seg_len = frame.groupby(["subject", "unit", "segment"]).size()
    flights = frame["flight"].dropna()
    return {
        "subjects": int(frame["subject"].nunique()),
        "units_per_subject_median": float(frame.groupby("subject")["unit"].nunique().median()),
        "keystrokes": len(frame),
        "keystrokes_per_subject_median": float(frame.groupby("subject").size().median()),
        "segments": int(seg_len.size),
        "segment_length_median": float(seg_len.median()),
        "keystrokes_in_segments_ge_11": float(seg_len[seg_len >= WINDOW].sum() / seg_len.sum()),
        "hold_median_ms": round(float(frame["hold"].median()) * 1000, 1),
        "hold_p99_ms": round(float(frame["hold"].quantile(0.99)) * 1000, 1),
        "flight_median_ms": round(float(flights.median()) * 1000, 1),
        "flight_p99_ms": round(float(flights.quantile(0.99)) * 1000, 1),
        "flight_negative_fraction": round(float((flights < 0).mean()), 4),
        "hold_nan_fraction": round(float(frame["hold"].isna().mean()), 5),
        "shifted_fraction": round(float(frame["shifted"].mean()), 4),
        "unk_fraction": round(float((frame["key"] == "UNK").mean()), 6),
        "distinct_keys": int(frame["key"].nunique()),
        "clock": clock_grid(frame),
    }


def cmu_resolution(dev: pd.DataFrame) -> float:
    """Smallest non-zero step in the CMU timing values (seconds)."""
    values = np.unique(np.round(dev.filter(like="H.").to_numpy().ravel(), 6))
    return float(np.round(np.diff(values).min(), 6))


def main() -> None:
    """Write data/processed/data_card_stats.json."""
    stats = {}
    dev = load_cmu(SOURCES["cmu"].target)  # development subjects only
    cmu = cmu_to_keystrokes(dev)
    stats["cmu_dev"] = describe(cmu) | {"timing_step_s": cmu_resolution(dev)}

    for source in ("aalto", "ca159"):
        frame = pd.read_parquet(PROCESSED / f"{source}.parquet")
        report = json.loads((PROCESSED / f"{source}_report.json").read_text())
        stats[source] = describe(frame) | {"counts": report["counts"],
                                          "parse_seconds": report["parse_seconds"]}  # fmt: skip

    with zipfile.ZipFile(SOURCES["aalto"].target) as zf:
        meta = aalto.read_metadata(zf)
    selected = read_split(DATA_ROOT / "aalto_user_ids.txt")
    chosen = meta[meta["PARTICIPANT_ID"].isin(selected)]
    stats["aalto"]["keyboard_type"] = chosen["KEYBOARD_TYPE"].value_counts().to_dict()
    stats["aalto"]["metadata_keyboard_type_all"] = meta["KEYBOARD_TYPE"].value_counts().to_dict()
    stats["aalto"]["metadata_layout_all"] = meta["LAYOUT"].value_counts().head(6).to_dict()

    out = PROCESSED / "data_card_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
