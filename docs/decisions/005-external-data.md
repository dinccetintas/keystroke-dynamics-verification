# 005 — Which external keystroke data to acquire, and how it may be used

- **Date:** 2026-12-03
- **Status:** accepted (2026-12-03), after two independent reviews
- **Phase:** data

## Question

CMU has 34 development identities, too few to learn an embedding that generalises to new people.
Which public datasets do we acquire and parse (brief Part 1), and what are they allowed to be used for
later (Part 2 training, Part 3 cohorts and background sets)?

## Target domain (verified at https://www.cs.cmu.edu/~keystroke/, 2026-12-03)

A laptop running Windows XP. One fixed password, `.tie5Roanl` + Return. 400 repetitions over 8 sessions,
with sessions at least one day apart. An external reference timer accurate to ±200 µs. Testing is across
sessions: enrol on sessions 1–4, test on 5–8. The referee for every data decision is CMU development
cross-validation (decisions 001 and 002). Results on an external set's own users are diagnostic only.

## Decision frame

A source is judged on five questions:

1. **Raw events:** does it record press time, release time and key label?
2. **Identities:** does it add distinct people?
3. **Similarity:** is it close to the target in device, text type, repetition, number of sessions and clock?
4. **Reproducibility:** can a script download it, under a usable licence, with a checksum we record?
5. **Testability:** can we measure its effect on CMU dev-CV?

The core trade-off is **similarity to the target against number of identities**. A second axis matters
for this target: **more than one session per person**. The test is across sessions, and only positives
taken from different sessions can teach an encoder to ignore day-to-day drift.

## Options considered

Evidence for every row: `docs/dataset_survey.md`.

| Option | For | Against |
| --- | --- | --- |
| Aalto 136M (desktop) | The brief's starting point. Raw events. About 10^5 identities. Physical keyboards after filtering. | Transcribed sentences. One session per person. Browser clock with 10–15 ms precision. |
| CA-159 (Zenodo 20635546) | Raw events. 159 people × 5 sessions: the only cheap raw-event source with several sessions per person. A second raw format to test the parser on. CC BY 4.0, 12.6 MB. | No accompanying paper. Transcribed paragraphs. Browser clock. A few mobile sessions. |
| KeyRecs fixed-text | Closest task to the target: a random 10-key password, 200 repetitions, 99 people. | The brief names it as not qualifying for Part 1. Column labels are permuted relative to the standard definitions (verified: 25,092 pairs, no exception). Own devices. The time between its two sessions is not stated. |
| GREYC-Web | Short strings typed repeatedly, with raw events. | No licence statement. Files contain logins and names (personal data). |

## Decision

- **Part 1 sources: Aalto 136M (desktop) and CA-159.** Each gets a scripted download that records a SHA-256,
  is parsed into the common representation, and gets a data card.
- **Device filter.** Physical keyboards only. Aalto: KEYBOARD_TYPE `full` or `laptop`. CA-159: sessions whose
  platform is a phone or tablet are dropped. The target device is a physical keyboard; touch typing is a
  different motor task.
- **Common representation:** per keystroke `(key, hold, flight)`, where flight = UD (release of the previous
  key to press of this key). The brief defines overlap as "negative flight time", which only UD can express.
  DD = hold(previous) + UD, so DD is recoverable without loss.
- **"With / without Part 1 data"** in the report means Aalto + CA-159.
- **KeyRecs is not Part 1 data.** If it is used at all, that is a separate Part 2 decision:
  - training only;
  - never a normalisation cohort or background set, because the brief's rule allows only development subjects
    or Part 1 data there;
  - labels corrected first;
  - reported as its own arm, outside the headline.

  The author may ask the brief's authors whether it is acceptable.
- **Found, not used:** every other candidate, with its reason, stays in the survey.

What we gave up: the most target-like source (KeyRecs) does not enter the headline comparison.

## Hypotheses for Part 2 (written now, tested there)

- H7: Aalto helps CMU dev-CV only after pre-training followed by fine-tuning on the CMU training half. The
  fine-tuning schedule is the same in every arm.
- H8: Positives from different sessions (CA-159) help more per identity than positives from a single session
  (Aalto). This is tested against an identity-matched Aalto subset.
- An arm is dropped only on CMU dev-CV evidence (decision 002 rule, after seed noise is measured).

## Risks and follow-ups (from the two reviews)

- **Clock grid as a shortcut.** Some devices record on an 8 ms grid. Within one source, the grid can identify
  a *person* (each person has their own device), not only the source. Part 2 snaps all sources, CMU included,
  to a common grid with jitter. Part 1 records the grid per participant in the data cards.
- **Length, Return key and editing keys as source cues.** Part 2 builds batches from one source at a time.
  Positive pairs from Aalto come from different sentences.
- **Window length** (about 11 keystrokes) is a Part 2 setting, not fixed here.
- **Compute.** Pre-train once per arm, then fine-tune per fold.

## Findings from the full parse (2026-12-03; the decision stands, the author is informed)

- **CA-159 sessions are mostly one sitting, not separate days.** From `session_start` in the files: the median time
  from a user's first to last session is 14 minutes, 627 of 632 gaps between sessions are under 1 hour, and 3 exceed
  24 hours. The README says only "5 separate sessions". H8 therefore compares *different texts in one sitting*
  (CA-159) with *different sentences in one sitting* (Aalto). Neither source has CMU's day-to-day drift. H8 is still
  run as written, and its result is reported with this limit. Only CMU itself has cross-day positives.
- **Aalto size: 20,000 of 162,056 eligible participants** (seeded; `data/aalto_user_ids.txt`). Measured cost:
  1,000 users in 5.8 s; 20,000 in 57 s and 88 MB of parquet; all 162,056 would need about 8 minutes and 700 MB in
  memory. 20,000 identities is already far beyond what a CPU model trains on in this project's time budget. Part 2
  chooses the training count. It may use fewer, or re-run `scripts/parse_external.py --n-users` with more, without
  a new download.
