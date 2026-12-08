"""Read the Aalto 136M keystroke zip into the common representation (decisions 005, 006).

The archive holds ``Keystrokes/files/<PARTICIPANT_ID>_keystrokes.txt`` (tab-separated, one
row per keystroke with press and release in epoch milliseconds) and
``metadata_participants.txt``. Members are read straight from the zip; nothing is extracted.

Rules specific to this source:

- **Key identity comes from KEYCODE** (JavaScript keyCode), never from LETTER: LETTER is
  empty for about 10% of participants and wrong at key rollover in about 0.4% of letter rows.
- Each row becomes a down and an up event, so the shared parser pairs, folds Shift (keycode
  16 rows) into ``shifted`` and applies the timing rules exactly as for streamed sources.
- A row that cannot be trusted (wrong field count, non-integer time, release <= press) is
  removed; where its section is known it becomes a break, so no flight bridges it.
- Exact duplicate rows are dropped. Files are UTF-8, with a Latin-1 fallback.
- Participants are kept only with a physical keyboard (``full``/``laptop``) and a ``qwerty``
  layout, like CMU.
"""

import zipfile
from collections import Counter, defaultdict

import pandas as pd

from keystroke.data.keystrokes import KEYSTROKE_COLUMNS, Event, parse_events, segment_records

MEMBER = "Keystrokes/files/{pid}_keystrokes.txt"
METADATA = "Keystrokes/files/metadata_participants.txt"
HEADER = "\t".join(
    ["PARTICIPANT_ID", "TEST_SECTION_ID", "SENTENCE", "USER_INPUT", "KEYSTROKE_ID",
     "PRESS_TIME", "RELEASE_TIME", "LETTER", "KEYCODE"]
)  # fmt: skip
META_HEADER = "\t".join(
    ["PARTICIPANT_ID", "AGE", "GENDER", "HAS_TAKEN_TYPING_COURSE", "COUNTRY", "LAYOUT",
     "NATIVE_LANGUAGE", "FINGERS", "TIME_SPENT_TYPING", "KEYBOARD_TYPE", "ERROR_RATE",
     "AVG_WPM_15", "AVG_IKI", "ECPC", "KSPC", "ROR"]
)  # fmt: skip
KEYBOARD_TYPES = ("full", "laptop")
LAYOUTS = ("qwerty",)

_NAMED = {
    8: "Backspace", 9: "Tab", 13: "Enter", 16: "Shift", 17: "Control", 18: "Alt",
    19: "Pause", 20: "CapsLock", 27: "Escape", 32: "Space", 33: "PageUp", 34: "PageDown",
    35: "End", 36: "Home", 37: "ArrowLeft", 38: "ArrowUp", 39: "ArrowRight",
    40: "ArrowDown", 45: "Insert", 46: "Delete", 91: "Meta", 92: "Meta",
    93: "ContextMenu", 144: "NumLock", 145: "ScrollLock", 225: "AltGraph",
    186: ";", 187: "=", 188: ",", 189: "-", 190: ".", 191: "/", 192: "`",
    219: "[", 220: "\\", 221: "]", 222: "'",
    59: ";", 61: "=", 173: "-",  # Firefox codes for the same keys
    109: "-", 110: ".", 111: "/",  # numeric keypad
}  # fmt: skip
KEYCODES = {
    **_NAMED,
    **{code: chr(code).lower() for code in range(65, 91)},  # A-Z
    **{code: chr(code) for code in range(48, 58)},  # 0-9
    **{code: str(code - 96) for code in range(96, 106)},  # keypad 0-9
    **{code: f"F{code - 111}" for code in range(112, 124)},  # F1-F12
}


def keycode_to_key(code: int) -> str:
    """Canonical key name for a JavaScript keyCode; UNK when unknown."""
    return KEYCODES.get(code, "UNK")


def decode(raw: bytes) -> str:
    """UTF-8, falling back to Latin-1 (a few Aalto files are not valid UTF-8)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def split_lines(text: str) -> list[str]:
    """Split on newline only.

    ``str.splitlines`` also breaks on U+0085 and other control characters, which occur
    inside sentences after the Latin-1 fallback.
    """
    return [line.removesuffix("\r") for line in text.split("\n")]


def read_metadata(zf: zipfile.ZipFile) -> pd.DataFrame:
    """Participant metadata as strings (the header differs from the readme, see survey)."""
    lines = split_lines(decode(zf.read(METADATA)))
    columns = lines[0].split("\t")
    rows = [fields for fields in (line.split("\t") for line in lines[1:])
            if len(fields) == len(columns)]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def eligible_participants(metadata: pd.DataFrame) -> list[str]:
    """IDs with a physical keyboard and a qwerty layout, in file order."""
    keep = metadata["KEYBOARD_TYPE"].isin(KEYBOARD_TYPES) & metadata["LAYOUT"].isin(LAYOUTS)
    return metadata.loc[keep, "PARTICIPANT_ID"].tolist()


def section_events(text: str, counts: Counter) -> dict[str, list[Event]]:
    """Events per TEST_SECTION_ID (sentence), in seconds from the section's first press.

    A 10-field line is a row whose LETTER was a TAB; any other field count is unreadable.
    """
    raw: dict[str, list[tuple[int, str, str, int | None]]] = defaultdict(list)
    seen: set[tuple] = set()
    last_press: dict[str, int] = {}
    for row, line in enumerate(split_lines(text)[1:]):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) not in (9, 10):
            counts["unreadable_row"] += 1
            if len(fields) > 1 and fields[1] in last_press:  # the section is still readable
                raw[fields[1]].append((last_press[fields[1]], "break", "", None))
            continue
        section = fields[1]
        try:
            press, release, keycode = int(fields[5]), int(fields[6]), int(fields[-1])
        except ValueError:
            counts["unreadable_row"] += 1
            if section in last_press:
                raw[section].append((last_press[section], "break", "", None))
            continue
        identity = (section, fields[4], press, release, keycode)
        if identity in seen:
            counts["duplicate_row"] += 1
            continue
        seen.add(identity)
        if release <= press:
            counts["unreadable_row"] += 1
            raw[section].append((press, "break", "", None))
            continue
        key = keycode_to_key(keycode)
        counts["label_unknown"] += key == "UNK"
        # One row is one keystroke: the pair id keeps its press and release together.
        raw[section] += [(press, "down", key, row), (release, "up", key, row)]
        last_press[section] = press

    events = {}
    for section, items in raw.items():
        downs = [t for t, kind, *_ in items if kind == "down"]
        start = min(downs) if downs else 0
        events[section] = [Event((t - start) / 1000, kind, key, pair)
                           for t, kind, key, pair in items]  # fmt: skip
    return events


def participant_keystrokes(zf: zipfile.ZipFile, pid: str, counts: Counter) -> pd.DataFrame:
    """All keystrokes of one participant, one unit per sentence, in ``KEYSTROKE_COLUMNS``."""
    text = decode(zf.read(MEMBER.format(pid=pid)))
    records = []
    for section, events in section_events(text, counts).items():
        segments = parse_events(events, counts)
        records += segment_records("aalto", f"aalto-{pid}", 1, section, segments)
    return pd.DataFrame.from_records(records, columns=KEYSTROKE_COLUMNS)
