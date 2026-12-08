"""Read the CA-159 Zenodo archive into the common representation (decisions 005, 006).

The archive holds ``dataset/userNNN/sessionK.json`` (159 users x 5 sessions). Each session
has a ``keystrokes`` stream of press/release events with browser ``KeyboardEvent.key``
names and epoch-millisecond times, plus ``mouse`` events. One session is one unit.

Rules specific to this source:

- Only ``.json`` members are read; the archive also contains a stray script, never run.
- Sessions typed on phones are dropped, judged from ``device_info`` (platform and user
  agent), not from the self-reported keyboard type, which is wrong for at least one phone.
- A mouse click between the first and the last keystroke is a break (the cursor moved).
- The ``pauses`` field is derived from the keystrokes and ignored.
"""

import json
import re
import zipfile
from collections import Counter

import pandas as pd

from keystroke.data.keystrokes import KEYSTROKE_COLUMNS, Event, parse_events, segment_records

MEMBER = re.compile(r"^dataset/(user\d{3})/session(\d)\.json$")
MOBILE_MARKERS = ("Android", "iPhone", "iPad", "Mobile")


def is_desktop(device_info: dict) -> bool:
    """Return True unless the platform or user agent names a phone or tablet."""
    platform = device_info.get("platform", "")
    agent = device_info.get("user_agent", "")
    if "arm" in platform.lower() or platform in ("iPhone", "iPad"):
        return False
    return not any(marker in agent for marker in MOBILE_MARKERS)


def session_events(record: dict) -> list[Event]:
    """Key events in seconds from the first keystroke, then click breaks inside typing."""
    keys = record["keystrokes"]
    if not keys:
        return []
    start = min(k["time"] for k in keys)
    end = max(k["time"] for k in keys)
    kinds = {"press": "down", "release": "up"}
    events = [Event((k["time"] - start) / 1000, kinds[k["event"]], k["key"]) for k in keys
              if k.get("event") in kinds]  # fmt: skip
    events += [Event((m["time"] - start) / 1000, "break", "") for m in record.get("mouse", [])
               if m.get("event") == "click" and start <= m["time"] <= end]  # fmt: skip
    return events


def read_sessions(zf: zipfile.ZipFile, counts: Counter) -> pd.DataFrame:
    """All desktop sessions as keystrokes in ``KEYSTROKE_COLUMNS``; counts what was dropped."""
    records = []
    for name in sorted(zf.namelist()):
        match = MEMBER.match(name)
        if not match:
            counts["members_skipped"] += not name.endswith("/")
            continue
        record = json.loads(zf.read(name))
        counts["sessions_total"] += 1
        if not is_desktop(record.get("device_info", {})):
            counts["sessions_mobile"] += 1
            continue
        counts["sessions_kept"] += 1
        user, number = match.group(1), int(match.group(2))
        segments = parse_events(session_events(record), counts)
        records += segment_records("ca159", f"ca159-{user}", number, str(number), segments)
    return pd.DataFrame.from_records(records, columns=KEYSTROKE_COLUMNS)
