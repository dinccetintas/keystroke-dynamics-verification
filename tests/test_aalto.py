"""Tests for the Aalto 136M reader (decisions 005 and 006).

A small zip with the Aalto layout is built in a temporary directory, so the tests need
neither the network nor the 1.6 GB archive. Each line imitates a quirk seen in the real
files: empty or wrong LETTER, a TAB as LETTER, a float time, a duplicate row, Latin-1 bytes.
"""

import math
import zipfile
from collections import Counter

import pytest

from keystroke.data.aalto import (
    HEADER,
    META_HEADER,
    decode,
    eligible_participants,
    keycode_to_key,
    participant_keystrokes,
    read_metadata,
    section_events,
)
from keystroke.data.cmu_keystrokes import KEYSTROKE_COLUMNS
from keystroke.data.keystrokes import parse_events


def line(section, ks_id, press, release, letter, keycode, pid="7"):
    return "\t".join(
        [pid, str(section), "the sentence", "the sentence", str(ks_id), str(press),
         str(release), letter, str(keycode)]
    )  # fmt: skip


@pytest.mark.parametrize(
    ("code", "key"),
    [(65, "a"), (87, "w"), (48, "0"), (32, "Space"), (13, "Enter"), (16, "Shift"),
     (20, "CapsLock"), (17, "Control"), (8, "Backspace"), (37, "ArrowLeft"), (186, ";"),
     (59, ";"), (189, "-"), (173, "-"), (190, "."), (222, "'"), (999, "UNK")],
)  # fmt: skip
def test_keycode_to_key(code, key):
    assert keycode_to_key(code) == key


def test_decode_falls_back_to_latin1():
    assert decode("é".encode()) == "é"
    assert decode("é".encode("latin-1")) == "é"


def test_section_events_take_identity_from_keycode_not_letter():
    text = "\n".join(
        [HEADER,
         line(1, 1, 1000, 1080, "h", 84),  # LETTER wrong at rollover: keycode 84 is t
         line(1, 2, 1100, 1180, "", 72)]   # LETTER empty: keycode 72 is h
    )  # fmt: skip
    events = section_events(text, Counter())["1"]
    downs = [e.key for e in events if e.kind == "down"]
    assert downs == ["t", "h"]
    assert events[0].t == 0.0 and events[1].t == pytest.approx(0.08)  # seconds from unit start


def test_shift_row_with_a_letter_label_is_still_shift():
    text = "\n".join([HEADER, line(1, 1, 1000, 1300, "W", 16), line(1, 2, 1100, 1180, "W", 87)])
    events = section_events(text, Counter())["1"]
    assert [e.key for e in events if e.kind == "down"] == ["Shift", "w"]


def test_unreadable_rows_become_breaks_and_are_counted():
    rows = [
        line(1, 1, 1000, 1080, "a", 65),
        line(1, 2, "1.475109e+12", 1180, "b", 66),  # float time
        line(1, 3, 1200, 1200, "c", 67),  # hold 0
        line(1, 4, 1300, 1250, "d", 68),  # release before press
        "7\t1\tshort line",  # wrong field count
        line(1, 5, 1400, 1480, "e", 69),
        line(1, 5, 1400, 1480, "e", 69),  # exact duplicate
    ]
    counts = Counter()
    events = section_events("\n".join([HEADER, *rows]), counts)["1"]
    assert [e.kind for e in events].count("break") == 4  # float, hold 0, reversed, short
    assert counts["unreadable_row"] == 4 and counts["duplicate_row"] == 1
    assert [e.key for e in events if e.kind == "down"] == ["a", "e"]


def test_wrong_field_count_mid_sentence_splits():
    rows = [line(1, 1, 1000, 1080, "a", 65), "7\t1\tthe\tsentence\t2\t1100\t1180\tb",
            line(1, 3, 1200, 1280, "c", 67)]  # fmt: skip
    counts = Counter()
    segments = parse_events(section_events("\n".join([HEADER, *rows]), counts)["1"], Counter())
    assert [[k.key for k in seg] for seg in segments] == [["a"], ["c"]]
    assert math.isnan(segments[1][0].flight) and counts["unreadable_row"] == 1


def test_control_characters_in_the_sentence_do_not_split_rows():
    # A cp1252 ellipsis decoded as Latin-1 is U+0085, which str.splitlines() treats as a
    # line break; the row must survive.
    bad = "\t".join(["7", "1", "a\x85b", "a\x85b", "1", "1000", "1080", "a", "65"])
    events = section_events("\n".join([HEADER, bad, line(1, 2, 1100, 1180, "b", 66)]), Counter())
    assert [e.key for e in events["1"] if e.kind == "down"] == ["a", "b"]


def test_overlapping_rows_of_one_key_stay_two_keystrokes():
    rows = [line(1, 1, 1000, 2300, "l", 76), line(1, 2, 1100, 1180, "l", 76)]
    counts = Counter()
    segments = parse_events(section_events("\n".join([HEADER, *rows]), Counter())["1"], counts)
    assert [k.key for k in segments[0]] == ["l", "l"]
    assert counts["auto_repeat"] == 0 and counts["unpaired_release"] == 0


def test_tab_as_letter_still_parses():
    tab_line = "\t".join(["7", "1", "s", "s", "1", "1000", "1080", "", "", "9"])
    events = section_events("\n".join([HEADER, tab_line]), Counter())["1"]
    assert [e.key for e in events if e.kind == "down"] == ["Tab"]


def make_zip(path, participants, meta_rows):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Keystrokes/files/metadata_participants.txt",
                    "\n".join([META_HEADER, *meta_rows]))  # fmt: skip
        for pid, lines in participants.items():
            zf.writestr(f"Keystrokes/files/{pid}_keystrokes.txt", "\n".join([HEADER, *lines]))
    return path


def meta(pid, keyboard, layout="qwerty"):
    fields = dict.fromkeys(META_HEADER.split("\t"), "0")
    fields.update(PARTICIPANT_ID=pid, KEYBOARD_TYPE=keyboard, LAYOUT=layout)
    return "\t".join(fields[c] for c in META_HEADER.split("\t"))


def test_eligible_participants_keep_physical_qwerty_keyboards(tmp_path):
    path = make_zip(tmp_path / "k.zip", {}, [
        meta("1", "full"), meta("2", "laptop"), meta("3", "on-screen"), meta("4", "small"),
        meta("5", "full", "azerty"),
    ])  # fmt: skip
    with zipfile.ZipFile(path) as zf:
        assert eligible_participants(read_metadata(zf)) == ["1", "2"]


def test_participant_keystrokes_end_to_end(tmp_path):
    rows = [
        line(10, 1, 1000, 1080, "T", 16),  # Shift (mislabelled)
        line(10, 2, 1050, 1130, "T", 84),  # T while Shift is down
        line(10, 3, 1200, 1270, "h", 72),
        line(11, 4, 5000, 5090, "a", 65),  # second sentence
    ]
    path = make_zip(tmp_path / "k.zip", {"7": rows}, [meta("7", "full")])
    counts = Counter()
    with zipfile.ZipFile(path) as zf:
        frame = participant_keystrokes(zf, "7", counts)
    assert list(frame.columns) == KEYSTROKE_COLUMNS
    assert frame.key.tolist() == ["t", "h", "a"]
    assert frame.shifted.tolist() == [True, False, False]
    assert frame.unit.tolist() == ["10", "10", "11"]
    assert (frame.source == "aalto").all() and (frame.subject == "aalto-7").all()
    assert frame.flight.iloc[1] == pytest.approx(0.07)  # 1.200 - 1.130
    assert math.isnan(frame.flight.iloc[2])  # first keystroke of the second unit
