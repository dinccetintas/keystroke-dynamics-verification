"""Parse the external sources into keystroke tables and count every parser rule.

Writes, per source (decisions 005 and 006):

- ``data/processed/<source>.parquet`` — keystrokes in the common representation (not committed);
- ``data/processed/<source>_report.json`` — rule counters, sizes and timing (not committed);
- ``data/<source>_user_ids.txt`` — the seeded participant selection and its train/val split
  (committed, so the exact population can be rebuilt from the checksummed download).

Usage::

    uv run python scripts/parse_external.py ca159
    uv run python scripts/parse_external.py aalto --n-users 20000

The archives are checked against their registered digests first. A selection different
from the committed ID list (e.g. ``--n-users 1000`` for a cost measurement) is refused
unless ``--overwrite-ids`` is given.
"""

import argparse
import json
import time
import zipfile
from collections import Counter
from multiprocessing import Pool

import pandas as pd

from keystroke.data import aalto, ca159
from keystroke.data.download import DATA_ROOT, SOURCES, verify_source
from keystroke.data.external_split import select_and_split, write_split

PROCESSED = DATA_ROOT / "processed"
VAL_FRACTION = 0.2


def _parse_aalto_chunk(pids: list[str]) -> tuple[pd.DataFrame, Counter]:
    counts = Counter()
    with zipfile.ZipFile(SOURCES["aalto"].target) as zf:
        frames = [aalto.participant_keystrokes(zf, pid, counts) for pid in pids]
    return pd.concat(frames, ignore_index=True), counts


def parse_aalto(
    n_users: int | None, seed: int, workers: int, overwrite_ids: bool
) -> tuple[pd.DataFrame, Counter]:
    """Select ``n_users`` eligible participants (seeded), parse them in parallel."""
    with zipfile.ZipFile(verify_source(SOURCES["aalto"])) as zf:
        metadata = aalto.read_metadata(zf)
        present = {name.split("/")[-1].split("_")[0] for name in zf.namelist()
                   if name.endswith("_keystrokes.txt")}  # fmt: skip
    eligible = [pid for pid in aalto.eligible_participants(metadata) if pid in present]
    split = select_and_split(eligible, n_users, VAL_FRACTION, seed)
    write_split(
        DATA_ROOT / "aalto_user_ids.txt",
        split,
        header=(f"# Aalto 136M: {len(split)} of {len(eligible)} eligible participants "
                f"(full/laptop, qwerty, file present), seed {seed}, val fraction {VAL_FRACTION}"),
        overwrite=overwrite_ids,
    )  # fmt: skip
    pids = sorted(split)
    chunks = [pids[i : i + 200] for i in range(0, len(pids), 200)]
    counts = Counter(participants_eligible=len(eligible), participants_metadata=len(metadata),
                     participants_selected=len(pids))  # fmt: skip
    with Pool(workers) as pool:
        results = pool.map(_parse_aalto_chunk, chunks)
    for _, chunk_counts in results:
        counts.update(chunk_counts)
    frame = pd.concat([f for f, _ in results], ignore_index=True)
    frame["split"] = frame["subject"].str.removeprefix("aalto-").map(split)
    return frame, counts


def parse_ca159(seed: int, overwrite_ids: bool) -> tuple[pd.DataFrame, Counter]:
    """Parse every desktop session and split users (seeded)."""
    counts = Counter()
    with zipfile.ZipFile(verify_source(SOURCES["ca159"])) as zf:
        frame = ca159.read_sessions(zf, counts)
    users = sorted(frame["subject"].str.removeprefix("ca159-").unique())
    split = select_and_split(users, None, VAL_FRACTION, seed)
    write_split(
        DATA_ROOT / "ca159_user_ids.txt",
        split,
        header=f"# CA-159: {len(split)} users with desktop sessions, seed {seed}, "
        f"val fraction {VAL_FRACTION}",
        overwrite=overwrite_ids,
    )
    frame["split"] = frame["subject"].str.removeprefix("ca159-").map(split)
    return frame, counts


def summarise(frame: pd.DataFrame) -> dict:
    """Numbers the data card needs, computed from the parsed table."""
    flights = frame["flight"].dropna()
    per_subject = frame.groupby("subject").size()
    return {
        "subjects": int(frame["subject"].nunique()),
        "keystrokes": len(frame),
        "keystrokes_per_subject_median": float(per_subject.median()),
        "units": int(frame.groupby(["subject", "unit"]).ngroups),
        "segments": int(frame.groupby(["subject", "unit", "segment"]).ngroups),
        "hold_nan_fraction": float(frame["hold"].isna().mean()),
        "flight_negative_fraction": float((flights < 0).mean()),
        "hold_median_s": float(frame["hold"].median()),
        "flight_median_s": float(flights.median()),
        "shifted_fraction": float(frame["shifted"].mean()),
        "unk_fraction": float((frame["key"] == "UNK").mean()),
        "split_subjects": frame.groupby("split")["subject"].nunique().to_dict(),
    }


def main() -> None:
    """Parse one source and write its table, report and ID list."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=["aalto", "ca159"])
    parser.add_argument("--n-users", type=int, default=None, help="Aalto only; default all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--overwrite-ids", action="store_true", help="replace the committed ID list"
    )
    args = parser.parse_args()

    start = time.perf_counter()
    if args.source == "aalto":
        frame, counts = parse_aalto(args.n_users, args.seed, args.workers, args.overwrite_ids)
    else:
        frame, counts = parse_ca159(args.seed, args.overwrite_ids)
    seconds = time.perf_counter() - start

    PROCESSED.mkdir(parents=True, exist_ok=True)
    table = PROCESSED / f"{args.source}.parquet"
    frame.to_parquet(table, index=False)
    report = {
        "source": args.source,
        "seed": args.seed,
        "parse_seconds": round(seconds, 1),
        "parquet_bytes": table.stat().st_size,
        "counts": dict(sorted(counts.items())),
        "summary": summarise(frame),
    }
    (PROCESSED / f"{args.source}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
