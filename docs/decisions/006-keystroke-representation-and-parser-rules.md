# 006 — Common keystroke representation and parser rules

- **Date:** 2026-12-03
- **Status:** accepted (2026-12-03), after two independent reviews; amended the same day (see end)
- **Phase:** data

## Question

How do raw key events from different sources (CMU rows, Aalto paired rows, CA-159 event streams) become one
sequence that a single encoder can read? What does the parser do with each of the brief's five messy cases?

## Representation

A **segment** is an ordered list of keystrokes. Each keystroke has five fields; times are in seconds:

- `key` — the physical key, case-folded. Printable characters are lower case (`R` → `r`, `!` → `1`); named keys
  use browser `KeyboardEvent.key` names (`Space`, `Enter`, …); `UNK` if unknown.
- `shifted` — 1 if Shift, CapsLock or AltGraph was active when the key went down.
- `hold` — release − press.
- `flight` — press − release of the previous keystroke in the segment (UD). It can be negative (overlap).
- `t_press` — the press time, kept for ordering and for DD = hold(previous) + flight.

`hold` and `flight` may be **NaN**: a timing we cannot trust is masked, not invented. The same mechanism carries
the Part 2 robustness test, where timings are dropped inside CMU evaluation attempts; each attempt must still
give exactly one score, so that test cannot split attempts. The first keystroke of a segment has flight NaN.

A source unit (a CMU attempt, an Aalto sentence, a CA-159 session) becomes one or more segments. The rule
splits a unit only where the typing itself was interrupted: a pause, an edit, a shortcut, a mouse click or an
unreadable row. **No flight is ever computed across an interruption.**

Why case-folded keys plus a flag: Aalto keycodes carry no case (`W` and `w` are both 87). Without the flag,
participants whose labels come only from keycodes would look lower-case-only, which is a group cue an encoder
could learn.

## Rules

Processing order: read rows → decide key identity → remove modifiers and set `shifted` → pair presses and
releases → order by press time → mask, then split.

| Case | Rule | Evidence (CMU: development subjects only; Aalto: 1,170–1,200 sampled participants; CA-159: all sessions) |
| --- | --- | --- |
| Overlapping keys | Kept, so flight is negative. Keystrokes are sorted by press time with a stable sort; ties keep file order. Never sort by `KEYSTROKE_ID`. | Negative UD: CMU 11.1% of cells, Aalto 20–24%, CA-159 10.3–10.6%. Aalto file order equals press order (0 inversions in 143,550 adjacent pairs), but `KEYSTROKE_ID` order does not (2,390 inversions). |
| Shift, CapsLock, AltGraph | Removed without a split. They set `shifted` on the keys pressed while they are active (CapsLock toggles). The shifted key keeps its own times; the modifier's lead time goes into that key's flight. | CMU `H.Shift.r` median is 94 ms. That matches capital-letter holds (Aalto 104 ms), not Shift holds (Aalto 243 ms, CA-159 328 ms). `UD.five.Shift.r` is never negative (min 86 ms, median 301 ms), consistent with the Shift press sitting inside that flight. CapsLock: used by 82 of 159 CA-159 users. |
| Control, Alt, Meta shortcuts | A key pressed while one of these is down is removed, and the segment is split. | Ctrl+V and Ctrl+Backspace are commands, not text (CA-159 169 Control events, Aalto 108 CTRL rows). |
| Press without release, release without press | Pairing is per physical key, first in, first out, so `S`↓ pairs with `s`↑. A release with no press is dropped. A press with no release keeps its key; its hold and the next keystroke's flight become NaN. | Unpaired events are below 0.01% in both sources once modifiers are excluded. Modifier events are counted separately (Shift auto-repeat explains the CA-159 Shift press/release imbalance). |
| Auto-repeat | A press of a key that is already down is ignored. The keystroke runs from the first press to the release, so its hold is long and the next rule masks it. | CA-159: about 2.9% of presses, 99.6% on arrows, Backspace, Delete and modifiers. They start ≥ 534 ms after the first press (5th percentile), then repeat every ~30 ms. Aalto shows no repeat signature. |
| Implausible hold | hold > **0.5 s** → hold = NaN. The keystroke stays, with no split. | 0.5 s is just below the measured auto-repeat onset. Long Aalto holds are mostly lost key-ups: 161 of 169 holds over 1 s have three or more other keys pressed inside them. Masking avoids planting fake values. External p99.99: Aalto 0.42 s, CA-159 0.45 s. |
| Implausible flight (pause) | flight > **5 s** → split. | A pause is not rhythm. External p99.99: Aalto 4.2 s, CA-159 4.4 s. The split affects 0.02–0.06% of flights. |
| Editing and navigation keys (Backspace, Delete, arrows, Home/End, Esc, F-keys…) | Removed, and the segment split. The keystroke just before a Backspace (the typo) is also removed. | CMU attempts are error-free (typos were retyped). Backspace is 4.8% of Aalto rows and 7.9% of CA-159 events. Clean runs remain long: in Aalto, 89% of content keys sit in runs of 11 or more. |
| Missing or wrong key labels | **Aalto:** key identity comes from KEYCODE (JavaScript keyCode; Firefox codes 59/61/173 map like 186/187/189). LETTER is not used for identity. **CA-159:** `Unidentified` → `UNK`, timing kept. Unknown codes → `UNK`. | Aalto LETTER disagrees with KEYCODE in 0.39–0.48% of a–z rows: mismatches at rollover look like labels shifted from a neighbouring row. Some Shift rows (keycode 16) carry a letter label. LETTER is empty for about 10% of participants. `Unidentified` on desktop CA-159: 44 events. |
| Unreadable rows | Aalto files are decoded as UTF-8 with a Latin-1 fallback. A line with the wrong number of fields, a non-integer time (e.g. `1.475109e+12`), or hold ≤ 0 is unusable: the keystroke is removed and the segment split. Exact duplicate rows are dropped. CA-159: only `.json` members are read. | About 0.75% of Aalto files are not UTF-8. The CA-159 zip contains a stray `.py` file, which is never executed. |
| Device | Aalto: KEYBOARD_TYPE `full` or `laptop`, LAYOUT `qwerty` (as CMU). CA-159: platform/user agent must be desktop (not Android, Linux armv8, iPhone). Self-report is not trusted. | Aalto: 2.1% small/on-screen, 1.9% non-qwerty. CA-159: 20 mobile sessions from 4 users; one reports "laptop". |
| CA-159 mouse clicks | A click during typing splits the segment. The `pauses` field is ignored (derived from keystrokes). | 517 clicks inside desktop typing spans (cursor repositioning). |

**Thresholds** come from the external data and from the measured auto-repeat onset, not from CMU. No dev-CV
validation subject shapes them. They are constants in code, and changing them needs a new decision record.

**CMU** rows are never filtered or split. The protocol scores every attempt. A CMU row becomes one segment of
11 keystrokes (`Shift.r` → key `r`, shifted 1; `Return` → `Enter`). It must convert back to the same 31 features
(round trip). The same model-input transform applies to every source, so CMU outliers (dev max UD 25.9 s) are
handled there. That transform (e.g. log or clip) is a Part 2 choice.

**Known source cues for Part 2** (decision 005): Enter appears only in CMU; clock grids differ (CMU 0.1 ms;
Aalto 1 ms for most participants, 8/16 ms for some; CA-159 1 ms). The data cards record them.

Every rule increments a counter per source. The counts go into the data cards.

## Hypotheses (P6–P8 written before parsing; reviewers' measurements noted)

- P6: the CMU round trip reproduces all 31 features within 1e-9 s. (Reviewers: DD = H + UD holds to 8.9e-16.)
- P7: negative flight is more frequent in the external sources than in CMU development data. Reviewers' samples
  suggest it holds for Aalto (≈ 20% vs 11%) but not for CA-159 (≈ 10%). The full parse decides.
- P8: unpaired events are below 1% of keystrokes per source. Likely true; the counters include modifier events
  so the result is not flattered.

## Options considered

| Option | For | Against |
| --- | --- | --- |
| Flight = DD | Always positive | Cannot express overlap, which is how the brief defines the case |
| Flight = UD (chosen) | Expresses overlap; DD recoverable | Negative values need care in models |
| Split at every defect (first draft) | Simple | Cannot represent a dropped timing inside one CMU attempt (Part 2 robustness) |
| NaN mask for bad timings, split only at interruptions (chosen) | One mechanism for messy data and the robustness test | The encoder must accept a mask |
| Key labels from LETTER, keycode as fallback (first draft) | Keeps case | LETTER is wrong at rollover and missing for whole participants |
| Physical key from keycode + `shifted` flag (chosen) | Same meaning in every source | Shifted punctuation collapses onto its base key |
| Thresholds from CMU development percentiles (first draft) | Anchored on the target | Uses validation-fold subjects; a lab-password anchor for transcription typing |
| Thresholds from external data and auto-repeat onset (chosen) | No leakage; tied to a physical mechanism | Less directly tied to the target |

## Risks and follow-ups

- Rules tuned on samples. The full parse reports every counter. A rule that removes more than a few percent
  of a source is revisited with a new decision.
- Editing keys and Enter remain source cues. Part 2 builds batches from one source at a time and decides whether
  Enter is masked.

## Amendment (2026-12-03, found by the first full parse; user informed)

Two rules misbehaved on real data and were changed before any training. Tests pin both.

1. **Command keys apply to the next key only.** A Control/Alt/Meta press whose release is never recorded
   (focus left the page, e.g. the Windows key) made every later key a "shortcut". One CA-159 session lost
   408 keys; 1,286 keys were removed in total. Now a command is consumed by the first key pressed after it.
   Removals dropped to 25.
2. **CapsLock no longer sets `shifted`; it is ignored like NumLock.** Its state at the start of a unit is
   unknown, and the data show toggling does not predict capitals. 63 of 771 CA-159 sessions came out more
   than 50% "shifted", although, for example, a session with 3–9 CapsLock presses had 4 capitals in 435–493
   letters. Aalto sentences show CAPS_LOCK followed by lower-case letters. `shifted` now comes from a held
   Shift/AltGraph, or from the character's case where the source records characters (CA-159).

**Correction (same day, from the full parse):** "Enter appears only in CMU" is almost, not exactly, true. Enter
ends every CMU attempt (9.1% of keystrokes). It occurs 14 times in the 12.4M Aalto keystrokes and once in CA-159
(counts after the second amendment). The source-cue risk is unchanged.

## Second amendment (2026-12-03, after the independent code review of gate C11; user informed)

An independent reviewer read only the code, the brief and this record. Each finding was reproduced on a synthetic
input and pinned by a test before the fix. The rules above keep their intent. These points make them precise:

1. **Aalto rows are not paired again.** A row is already one keystroke. Re-pairing its press and release by key
   joined the press of one row to the release of another when the same key appeared in two overlapping rows: it
   made up a hold and dropped a keystroke (1,102 times). Events now carry the row's id, and pairing uses it. The
   long row's hold is masked.
2. **Command keys.** A key pressed while Control, Alt or Meta is down is a shortcut, until that command key's own
   release. Only when that release is missing does the command apply to the next key alone; any key uses it up,
   an edit key included. The release counts as missing when the same key is pressed again more than 1 s later
   (auto-repeat presses come faster). This keeps the first amendment's protection and also removes Ctrl+C,
   Ctrl+V typed with Ctrl held down.
3. **Backspace removes what it deleted.** That is one keystroke per Backspace, searched back across segment
   boundaries, so a run of Backspaces removes a run of keys. With a command key held (Ctrl/Alt+Backspace) it
   removes the last word. Check against the files: in CA-159, `=` (next to Backspace) is pressed 143 times but
   never appears in a prompt or in the final typed text. The old rule kept 143 of them; the new one keeps none.
   Removal is now 6.0% of Aalto content keys and 9.1% of CA-159's. That exceeds the "few percent" review line
   above, so it is recorded here. These keystrokes are not in the final text, and CMU attempts contain no
   deleted keystrokes, so the rule stays.
4. **Wrong field count** in an Aalto row now splits the segment, as the rules table says. It was dropped without
   a split. Files are split on newline only: `str.splitlines` also broke rows at U+0085, which the Latin-1
   fallback produces inside sentences.
5. **Clarification: a masked hold also masks the next flight.** A hold over 0.5 s means the release time is wrong
   (a lost or late key-up), so a flight measured from it is wrong too. The pause rule then uses press-to-press
   time over 5.5 s. The code already did this; the table above did not say it.
6. **Not changed: a Shift whose release is lost** marks later keys `shifted`. Measured in CA-159, where letter
   case is recorded: 14 lower-case letters out of 2,518 typed with Shift down, in 7 sessions. Too rare to justify
   a rule.

`make parse-external` was re-run. The data cards carry the new counts; CMU is unaffected.
