"""Common keystroke representation and the parser rules of decision 006.

Every source becomes a list of **segments**; a segment is an ordered list of keystrokes
``(key, shifted, hold, flight, t_press)`` in seconds, where ``flight`` is UD (press minus
the previous keystroke's release; negative when keys overlap). A timing we cannot trust
is NaN, never invented. A unit is split only where typing was interrupted, so no flight
is ever computed across an interruption.

Source readers (``aalto.py``, ``ca159.py``) turn their files into ``Event`` streams with
canonical key names; ``parse_events`` applies the rules and counts every action in a
``Counter`` that feeds the data cards. CMU rows never pass through these rules: they are
converted directly in ``cmu_keystrokes.py`` because the protocol scores every attempt.
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

HOLD_MAX = 0.5  # s; just below the measured auto-repeat onset (CA-159 5th pct 0.534 s)
FLIGHT_MAX = 5.0  # s; external p99.99 is 4.2-4.4 s, a longer gap is a pause, not rhythm
REPEAT_GAP = 1.0  # s; auto-repeat presses follow each other by < 0.6 s (onset ~0.53 s, then ~30 ms)

SHIFT_KEYS = frozenset({"Shift", "AltGraph"})
COMMAND_KEYS = frozenset({"Control", "Alt", "Meta"})
# CapsLock is ignored: its state at the start of a unit is unknown and, in the data, it
# does not predict capitals (decision 006 amendment). Case comes from the character.
IGNORED_KEYS = frozenset({"NumLock", "ScrollLock", "CapsLock"})
NAMED_CONTENT_KEYS = frozenset({"Space", "Enter", "UNK"})

# US layout: the shifted character and the physical key it comes from.
SHIFTED_SYMBOLS = dict(zip('!@#$%^&*()_+{}|:"<>?~', "1234567890-=[]\\;',./`", strict=True))


KEYSTROKE_COLUMNS = [
    "source", "subject", "session", "unit", "segment", "idx",
    "key", "shifted", "hold", "flight", "t_press",
]  # fmt: skip


@dataclass(frozen=True)
class Event:
    """One key event: ``kind`` is "down", "up" or "break" (an interruption, no key).

    ``pair`` is set when the source already pairs press and release (an Aalto row is one
    keystroke): the down and up with the same ``pair`` belong together and are never
    re-paired by key. Event streams (CA-159) leave it None and pair by physical key.
    """

    t: float
    kind: str
    key: str
    pair: int | None = None


@dataclass
class Keystroke:
    """A paired keystroke; ``hold`` and ``flight`` are filled in by ``parse_events``."""

    key: str
    shifted: bool
    press: float
    release: float = math.nan
    removed: bool = False
    hold: float = math.nan
    flight: float = math.nan


def canonical_key(raw: str) -> tuple[str, bool]:
    """Map a browser ``KeyboardEvent.key`` value to (physical key, character implies Shift).

    Letters are case-folded and shifted symbols map to their base key, so the same
    physical key has one name in every source. ``Unidentified`` and empty names are UNK.
    """
    if raw in ("", "Unidentified", "Dead"):
        return "UNK", False
    if raw == " ":
        return "Space", False
    if len(raw) == 1:
        if raw in SHIFTED_SYMBOLS:
            return SHIFTED_SYMBOLS[raw], True
        lower = raw.lower()
        return lower, lower != raw
    return raw, False


def key_class(key: str) -> str:
    """Which rule applies to a canonical key: content, shift, command, ignore or edit.

    Any named key that is not text, a modifier or ignored (Backspace, arrows, F-keys,
    media keys...) is "edit": it interrupts typing.
    """
    if key in SHIFT_KEYS:
        return "shift"
    if key in COMMAND_KEYS:
        return "command"
    if key in IGNORED_KEYS:
        return "ignore"
    if len(key) == 1 or key in NAMED_CONTENT_KEYS:
        return "content"
    return "edit"


def _command_releases(events: list[Event]) -> set[int]:
    """Return the indices of command-key presses whose own release is recorded.

    A press whose release is lost (focus left the page) must not turn the rest of the
    unit into shortcuts. Walking forward over the same key: a release ends the press;
    another press more than ``REPEAT_GAP`` after the previous one means the release was
    lost; closer presses are auto-repeat.
    """
    released = set()
    for i, event in enumerate(events):
        if event.kind != "down" or key_class(canonical_key(event.key)[0]) != "command":
            continue
        if event.pair is not None:
            released.add(i)
            continue
        last = event.t
        for later in events[i + 1 :]:
            if later.key != event.key:
                continue
            if later.kind == "up":
                released.add(i)
                break
            if later.t - last > REPEAT_GAP:
                break
            last = later.t
    return released


def _remove_typed(segments: list[list[Keystroke]], word: bool, counts: Counter) -> None:
    """Remove what a Backspace deleted.

    That is the last kept keystroke or, with a command key held (Ctrl/Alt+Backspace), the
    last word and the spaces after it. The search crosses segment boundaries, because an
    earlier Backspace already closed the segment.
    """
    kept = [stroke for segment in segments for stroke in segment if not stroke.removed]
    seen_text = False
    for stroke in reversed(kept):
        if word and stroke.key == "Space" and seen_text:
            break
        stroke.removed = True
        counts["typo_removed"] += 1
        seen_text = seen_text or stroke.key != "Space"
        if not word:
            break


def _pair_events(events: list[Event], counts: Counter) -> list[list[Keystroke]]:
    """First pass: pair downs and ups, apply modifier/edit/break rules.

    Returns raw segments of ``Keystroke`` objects (times only, no hold/flight yet).
    """
    segments: list[list[Keystroke]] = [[]]
    held: dict = {}  # content keys currently down, by key (streams) or (key, pair) (rows)
    suppressed: set = set()  # keys pressed inside a shortcut; their release is expected
    shift_down: set = set()
    command_down: set = set()  # commands whose release is recorded: active until it
    one_shot = False  # a command whose release is lost: applies to the next key only
    released = _command_releases(events)

    def split() -> None:
        if segments[-1]:
            segments.append([])

    for i, event in enumerate(events):
        if event.kind == "break":
            counts["break_split"] += 1
            split()
            continue
        key, char_shifted = canonical_key(event.key)
        handle = key if event.pair is None else (key, event.pair)
        cls = key_class(key)
        is_down = event.kind == "down"
        if cls in ("shift", "command", "ignore"):
            counts["modifier_events"] += 1
            if cls == "shift":
                (shift_down.add if is_down else shift_down.discard)(handle)
            elif cls == "command":
                if not is_down:
                    command_down.discard(handle)
                elif i in released:
                    command_down.add(handle)
                else:
                    one_shot = True
            continue
        command_active = bool(command_down) or one_shot
        if is_down:
            one_shot = False  # any non-modifier key uses up a command whose release is lost
        if cls == "edit":
            if is_down:
                counts["edit_split"] += 1
                if key == "Backspace":
                    _remove_typed(segments, command_active, counts)
                split()
            continue
        # content key
        if is_down:
            if handle in held:
                counts["auto_repeat"] += 1
                continue
            if command_active:
                counts["shortcut_removed"] += 1
                suppressed.add(handle)
                split()
                continue
            stroke = Keystroke(key, bool(shift_down) or char_shifted, event.t)
            held[handle] = stroke
            segments[-1].append(stroke)
        elif handle in held:
            held.pop(handle).release = event.t
        elif handle in suppressed:
            suppressed.discard(handle)
        else:
            counts["unpaired_release"] += 1
    counts["unpaired_press"] += len(held)
    return [segment for segment in segments if segment]


def _apply_timing_rules(raw: list[Keystroke], counts: Counter) -> list[list[Keystroke]]:
    """Second pass on one raw segment: hold and flight, masks and splits on timing."""
    out: list[list[Keystroke]] = [[]]
    prev: Keystroke | None = None
    for stroke in raw:
        if stroke.removed:
            continue
        hold = stroke.release - stroke.press
        if hold <= 0:  # NaN compares False, so an unreleased key passes through
            counts["hold_nonpositive"] += 1
            out.append([])
            prev = None
            continue
        if hold > HOLD_MAX:
            counts["hold_masked"] += 1
            hold = math.nan
        stroke.hold = hold
        flight = math.nan
        if prev is not None:
            if math.isnan(prev.hold):
                gap_too_long = stroke.press - prev.press > FLIGHT_MAX + HOLD_MAX
            else:
                flight = stroke.press - prev.release
                gap_too_long = flight > FLIGHT_MAX
            if gap_too_long:
                counts["pause_split"] += 1
                out.append([])
                flight = math.nan
        stroke.flight = flight
        out[-1].append(stroke)
        prev = stroke
    return [segment for segment in out if segment]


def parse_events(events: Iterable[Event], counts: Counter) -> list[list[Keystroke]]:
    """Turn one unit's events into segments of keystrokes (decision 006).

    Events are sorted by time with a stable sort, so ties keep input order. ``counts``
    is updated in place with how often each rule fired, plus ``keystrokes`` and
    ``segments`` totals.
    """
    ordered = sorted(events, key=lambda e: e.t)
    segments = []
    for raw in _pair_events(ordered, counts):
        segments.extend(_apply_timing_rules(raw, counts))
    counts["segments"] += len(segments)
    counts["keystrokes"] += sum(len(s) for s in segments)
    return segments


def segment_records(
    source: str, subject: str, session: int, unit: str, segments: list[list[Keystroke]]
) -> list[tuple]:
    """Rows in ``KEYSTROKE_COLUMNS`` order for one unit's segments."""
    return [
        (source, subject, session, unit, s, i, k.key, k.shifted, k.hold, k.flight, k.press)
        for s, segment in enumerate(segments)
        for i, k in enumerate(segment)
    ]
