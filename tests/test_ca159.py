"""Tests for the CA-159 reader (decisions 005 and 006).

A small zip with the CA-159 layout (``dataset/userNNN/sessionK.json``) is built in a
temporary directory. It includes the quirks found in the real archive: a stray non-JSON
file, a phone session that reports a laptop, mouse clicks during typing, case-changed
releases and Shift auto-repeat.
"""

import json
import zipfile
from collections import Counter

import pytest

from keystroke.data.ca159 import is_desktop, read_sessions, session_events
from keystroke.data.cmu_keystrokes import KEYSTROKE_COLUMNS

WINDOWS = {"platform": "Win32", "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
ANDROID = {"platform": "Linux armv81", "user_agent": "Mozilla/5.0 (Linux; Android 10; K)"}
IPHONE = {"platform": "iPhone", "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7)"}


def ev(key, kind, t):
    return {"key": key, "event": kind, "time": t, "cursor": 0, "is_modifier": False,
            "is_correct": True}  # fmt: skip


def session(user, number, keystrokes, device=WINDOWS, mouse=(), keyboard="laptop"):
    return {
        "user_id": user, "session_number": number, "device_info": device,
        "participant_info": {"keyboard_type": keyboard}, "keystrokes": list(keystrokes),
        "pauses": [], "mouse": list(mouse),
    }  # fmt: skip


@pytest.mark.parametrize(
    ("device", "desktop"), [(WINDOWS, True), (ANDROID, False), (IPHONE, False),
                            ({"platform": "MacIntel", "user_agent": "Macintosh"}, True)],
)  # fmt: skip
def test_is_desktop_uses_platform_not_self_report(device, desktop):
    assert is_desktop(device) is desktop


def test_session_events_are_in_seconds_and_clicks_inside_typing_are_breaks():
    keys = [ev("S", "press", 1000), ev("s", "release", 1080), ev("o", "press", 1300),
            ev("o", "release", 1370)]  # fmt: skip
    mouse = [{"event": "click", "time": 500}, {"event": "click", "time": 1200},
             {"event": "move", "time": 1250}]  # fmt: skip
    events = session_events(session("user001", 1, keys, mouse=mouse))
    assert [(e.t, e.kind, e.key) for e in events] == [
        (0.0, "down", "S"), (0.08, "up", "s"), (0.3, "down", "o"), (0.37, "up", "o"),
        (0.2, "break", ""),
    ]  # fmt: skip


def write_zip(path, sessions, extra=None):
    with zipfile.ZipFile(path, "w") as zf:
        for s in sessions:
            zf.writestr(f"dataset/{s['user_id']}/session{s['session_number']}.json", json.dumps(s))
        for name, content in (extra or {}).items():
            zf.writestr(name, content)
    return path


def test_read_sessions_end_to_end(tmp_path):
    typing = [
        ev("Shift", "press", 1000), ev("Shift", "press", 1534), ev("H", "press", 1550),
        ev("h", "release", 1630), ev("Shift", "release", 1650),
        ev("i", "press", 1700), ev("i", "release", 1780),
    ]  # fmt: skip
    path = write_zip(
        tmp_path / "dataset.zip",
        [session("user001", 1, typing), session("user002", 1, typing, device=IPHONE)],
        extra={"dataset/user046/import json.py": "raise SystemExit('never run')"},
    )
    counts = Counter()
    with zipfile.ZipFile(path) as zf:
        frame = read_sessions(zf, counts)
    assert list(frame.columns) == KEYSTROKE_COLUMNS
    assert frame.subject.tolist() == ["ca159-user001"] * 2
    assert frame.key.tolist() == ["h", "i"] and frame.shifted.tolist() == [True, False]
    assert frame.hold.iloc[0] == pytest.approx(0.08)
    assert frame.flight.iloc[1] == pytest.approx(0.07)
    assert counts["sessions_mobile"] == 1 and counts["sessions_kept"] == 1
    assert counts["unpaired_release"] == 0
