# Data card — CMU Keystroke Dynamics Benchmark (target)

Source: https://www.cs.cmu.edu/~keystroke/ , file `DSL-StrongPasswordData.csv`, MD5 `470235f96568f28f9ea0da62234ec857`
(published on the page; checked by `make data`). Killourhy & Maxion, "Comparing Anomaly Detectors for Keystroke
Dynamics", DSN 2009. Terms: "freely available for use"; the authors ask to be told about publications. No formal licence.

Statistics below are for the **34 development subjects only**. The 17 evaluation subjects are locked
(`position % 3 == 2`); no number is computed for them before the `pre-eval-freeze` tag. Numbers come from
`scripts/data_card_stats.py`.

| Field | Value |
| --- | --- |
| Users | 51 in total; 34 development, 17 evaluation (locked) |
| Attempts per user | 400: 8 sessions × 50, "at least one day between sessions" (dataset page) |
| Text | One fixed password, `.tie5Roanl` + Return. Errors were retyped, so every attempt is error-free |
| Device | "a laptop running Windows XP" (dataset page). Keyboard model not stated |
| Clock | External reference clock, "accurate to within ±200 microseconds" (dataset page). Values are stored at 0.1 ms |
| Raw form | Features, not events: 11 holds, 10 DD, 10 UD per attempt, in seconds |

## How it enters the common representation

One CSV row becomes one segment of 11 keystrokes (`src/keystroke/data/cmu_keystrokes.py`): `Shift.r` becomes key `r`
with `shifted = 1`, `Return` becomes `Enter`, flight = UD (NaN for the first key), and press times are cumulative DD.
The conversion is exact: a property test and a test on the real development rows convert back to the same
31 features within 1e-9 s (prediction P6, confirmed).

## What was filtered

Nothing. Every attempt is scored by the protocol, so CMU rows are never filtered, split or masked. Outliers (the
largest development UD is 25.9 s) are left to the model-input transform, which is a Part 2 choice and applies to every
source alike.

## Shape and timing (development subjects)

| | |
| --- | --- |
| Keystrokes | 149,600 (4,400 per subject; 11 per attempt) |
| Distinct keys | 11 |
| Hold, median / p99 | 86.1 ms / 178.4 ms |
| Flight (UD), median / p99 | 102.8 ms / 968.6 ms |
| Negative flight (overlap) | 11.07% of flights |
| `shifted` | 9.09% of keystrokes (the `R`, 1 of 11) |
| Missing timings | none |

## What the other sources must be compared with

- **Fixed text, many repetitions, many days.** Each person types the same 11 keys 400 times across 8 days. No
  external source has this.
- **Enter ends every attempt** (9.1% of keystrokes). It is almost absent from the external sources (Aalto: 14
  keystrokes; CA-159: 1), so it is a source cue that Part 2 must handle.
- **Clock.** 0.1 ms values from a ±200 µs clock; browser sources record whole milliseconds.
