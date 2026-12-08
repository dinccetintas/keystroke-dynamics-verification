# Data card — Aalto 136M Keystrokes (desktop)

Source: https://userinterfaces.aalto.fi/136Mkeystrokes/ , `Keystrokes.zip` (1,572,785,433 B). Dhakal, Feit,
Kristensson, Oulasvirta, "Observations on Typing from 136 Million Keystrokes", CHI 2018, doi:10.1145/3173574.3174220.
Licence (readme in the zip): non-commercial research use with attribution. No checksum is published, so the SHA-256 was
pinned at the first download (`data/checksums.sha256`); `make data-external` refuses any other file.

Reproduce: `make data-external` then `make parse-external`. Numbers come from `scripts/data_card_stats.py`.

| Field | Value |
| --- | --- |
| Users | **20,000** used (seed 0; list in `data/aalto_user_ids.txt`: 16,000 train, 4,000 val), out of 162,056 eligible |
| Attempts per user | 15 sentences, one online test. There is no session field: one session per person |
| Text | Transcribed English sentences, drawn from 1,525 (Enron mobile + Gigaword), 3 words to 70 characters (paper) |
| Device | Own keyboard and browser. Used: laptop 11,127, full-size 8,873 (self-reported KEYBOARD_TYPE) |
| Clock | Browser `Date.now()`, whole milliseconds; "expected precision on a regular computer is 10–15 ms" (paper). 660 of the 20,000 users (3.3%) have more than 90% of holds on an 8 ms grid |
| Raw form | One row per key: press time, release time, LETTER, JavaScript KEYCODE |

## What was filtered and why

**Participants** (metadata, 168,594 rows):

| Step | Kept | Why |
| --- | --- | --- |
| KEYBOARD_TYPE `full` or `laptop` | drops small 1,886, on-screen 1,699 | Physical keyboards only, like CMU |
| LAYOUT `qwerty` | drops qwertz 1,979, azerty 1,082, dvorak 209, others | Same key positions as CMU |
| Keystroke file present | 162,056 eligible | |
| Seeded sample of 20,000 | 20,000 | Parsing 20,000 takes about a minute and 88 MB; all 162,056 would take about 8 min and 700 MB for identities a CPU model cannot use yet. Part 2 picks the training count; it can only shrink this list or re-run the script with a larger `--n-users` |

**Keystrokes** (parser counters, decision 006):

| Rule | Count | Note |
| --- | --- | --- |
| Shift / AltGraph / CapsLock / NumLock events removed, `shifted` set | 1,133,006 events | Modifiers are not keystrokes in CMU |
| Editing and navigation keys removed, segment split | 809,640 | CMU attempts contain no edits |
| Keystroke deleted by a Backspace removed (one per Backspace; a word for Ctrl/Alt+Backspace) | 789,008 | 6.0% of content keys. By design: CMU errors were retyped, not corrected, so CMU has no deleted keystrokes |
| Implausible hold (> 0.5 s) masked to NaN; the next flight is NaN too | 7,525 | 0.06% of holds. Mostly lost or late key-ups, so the release time and the flight from it are wrong |
| Pause (flight > 5 s) split | 3,500 | |
| Unreadable row (wrong field count, non-integer time, release ≤ press) → removed, split | 2,581 | Files are split on newline only; other control characters occur inside sentences |
| Unknown KEYCODE → `UNK` | 315 rows | 168 `UNK` keystrokes remain (0.0013%) |
| Shortcut key (Ctrl/Alt/Meta + key) removed | 275 | |

Each row is already one keystroke, so its press and release are never paired again by key: two rows of the same key that overlap in time (a late key-up) stay two keystrokes, and the long one is masked. No auto-repeat or unpaired event occurs in Aalto.

Key identity comes from KEYCODE, not LETTER. KEYCODE agrees with LETTER on 99.08% of 262k checked rows; the remaining
mismatches are token spellings, except keycode 192, which is `'` on UK layouts (34 rows).

## Result

| | Aalto | CMU dev |
| --- | --- | --- |
| Keystrokes | 12,449,235 (622 per user) | 149,600 |
| Segments; median length | 671,291; 15 | 13,600; 11 |
| Keystrokes in segments of ≥ 11 | 89.9% | 100% |
| Distinct keys | 50 | 11 |
| Hold, median / p99 | 104 / 218 ms | 86.1 / 178.4 ms |
| Flight, median / p99 | 60 / 1,088 ms | 102.8 / 968.6 ms |
| Negative flight | **22.6%** | 11.1% |
| `shifted` | 3.6% | 9.1% |
| Hold NaN | 0.06% | 0 |

## How it differs from CMU

- Many people, little per person: 20,000 people × 622 keystrokes, one sitting, varied sentences. CMU: 51 × 4,400,
  one password over 8 days. Positive pairs from Aalto are same-day, so Aalto teaches "who is typing" but not "the same
  person on another day".
- Faster and more overlapped typing (half the median flight, twice the overlap). Prediction P7 (more overlap than
  CMU) holds here.
- Browser clock in whole milliseconds, and an 8 ms grid for 3.3% of users. A model could tell sources, and even these
  users, apart by the grid; Part 2 must test that it does not.
- Enter is almost absent (14 keystrokes), while it ends every CMU attempt.
