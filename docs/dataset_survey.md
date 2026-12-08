# Public keystroke dataset survey (Part 1)

Access date for every source below: **2026-12-03**. Purpose: choose which external datasets pre-train the
per-keystroke `(key, hold, flight)` encoder that is later evaluated on CMU (Killourhy & Maxion 2009, `.tie5Roanl`, 51
subjects). Each source lists its evidence; the recommendation follows at the end.

Evidence tags: **[V]** verified in a primary source opened at the access date (page, README, paper section, API record or
a byte sample); **[S]** secondary source only (search summary or another paper); **[U]** unverified, no source could
be opened.

How data was inspected without downloading archives: zip central directories were read with HTTP range requests, then
single small members (README, one participant file) were extracted the same way. No archive larger than ~5 MB was
downloaded in full. Reading the Aalto central directory alone transferred ~20 MB of range data per listing.

## Summary table

| Dataset | Users | Text type | Device | Raw press + release + key | Access | Licence | Download | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aalto 136M (desktop) | 168,593 files [V] | transcribed sentences, 15/user | full + laptop keyboards; ~2% touch/small | yes, ms epoch, letter + JS keycode [V] | direct HTTP, scriptable [V] | non-commercial research, attribution [V] | 1,572,785,433 B zip [V] | usable-with-caveats |
| KeyRecs fixed-text | 99 [V] | fixed random password `vpwjkeurkb`, 200 reps | own keyboards via web [V] | no: hold + DD/DU/UD/UU per pair, seconds [V] | Zenodo direct [V] | CC BY 4.0 [V] | 5.7 MB (+25.4 MB free text) [V] | usable-with-caveats |
| GREYC-Web | 118 [V] | imposed + own login/password | own keyboards via browser [V] | yes, key code + timestamp per event [V] | direct HTTP [V] | none stated [V] | 22,156,412 B tar.gz [V] | usable-with-caveats |
| Zenodo "Keystroke Dynamics Dataset for Continuous Authentication Research" (CA-159) | 159 [V] | transcribed paragraphs, 5 sessions | laptop / external keyboard (self-report) [V] | yes, key name + press/release ms [V] | Zenodo direct [V] | CC BY 4.0 [V] | 12,632,407 B zip [V] | usable-now |
| GREYC 2009 (keystroke.db) | 133 [V] | fixed `greyc laboratory` | laptop keyboard + USB keyboard [V] | yes, key code + timestamp [V] | file link returned HTTP 403 [V] | scholarly research only, cite [V] | unknown | usable-with-caveats |
| BB-MAS (SU-AIS) | 117 [V] | 2 fixed texts x10 + free text | Dell KB212-B desktop (+ phone/tablet) [V] | yes, key + direction + ms time [V] | IEEE DataPort, login required [V] | CC BY 4.0 [V] | 1.49 GB zip (all modalities) [V] | usable-with-caveats |
| neuroQWERTY MIT-CSXPD (PhysioNet) | 85 [V] | home-style typing in a word processor | one Lenovo G50-70 laptop [V] | yes, key + press + release [V] | PhysioNet direct [V] | ODC-By 1.0 [V] | 7.3 MB [V] | usable-with-caveats |
| EmoSurv | 124 visited [V] | fixed + free text after emotion induction | physical keyboards only [V] | yes, key code + key down/up [V] | IEEE DataPort, login [V] | conflicting text, see below [V] | ~5.3 MB [V] | usable-with-caveats |
| KeySense (Parkinson's Institute) | 3,565 [V] | pre-set passages, 2,000 keystrokes/user | unverified [U] | no key identity: hand L/R/S + key column [V] | Zenodo direct [V] | CC BY 4.0 [V] | 100.8 MB [V] | usable-with-caveats |
| CMU LASER-2012 (free vs transcribed) | 20 [V] | transcription + free composition | unverified [U] | hold + DD per key name (press/release reconstructible) [V] | direct HTTP [V] | none stated [V] | 2,422,995 B zip [V] | rejected |
| Aalto mobile (typing37k) | 37,370 [V] | transcribed sentences | touchscreen [V] | yes, PRESS_TIME / RELEASE_TIME / keycode [V] | direct HTTP [V] | data licence not stated [V] | 0.84-5.6 GB [V] | rejected |
| KVC (Aalto-derived) | 115,120 desktop dev [V] | transcribed sentences | as Aalto | yes [V] | Google Form + CodaLab sign-up [V] | none stated [V] | unknown | rejected |

Remaining candidates are rejected or unverified; see "Rejected candidates".

## Aalto 136M Keystrokes (desktop) — detail

- Source: https://userinterfaces.aalto.fi/136Mkeystrokes/ ; zip
  `https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip`. HEAD on 2026-12-03: HTTP 200, `Content-Length:
  1572785433`, `Last-Modified: Thu, 29 Mar 2018`, `Accept-Ranges: bytes` [V]. Landing page says "1.4 GB zipped, 16 GB
  unzipped" [V]; the central directory sums to 18,854,241,824 B uncompressed [V].
- Citation: Dhakal, Feit, Kristensson, Oulasvirta. Observations on Typing from 136 Million Keystrokes. CHI 2018.
  doi:10.1145/3173574.3174220 [V, readme.txt].
- Licence (readme.txt inside the zip) [V]: "You are free to use this data for non-commercial use in your own research
  or projects with attribution to the authors." No registration or email.
- Layout [V]: `Keystrokes/files/<PARTICIPANT_ID>_keystrokes.txt` (168,593 files) plus `metadata_participants.txt` and
  `readme.txt`. Tab-separated columns: PARTICIPANT_ID, TEST_SECTION_ID, SENTENCE, USER_INPUT, KEYSTROKE_ID,
  PRESS_TIME, RELEASE_TIME, LETTER, KEYCODE. One row per key (press and release on the same row); timestamps are epoch
  milliseconds; LETTER is the typed character or a token (`SHIFT`, `BKSP`); KEYCODE is the JavaScript keyCode (e.g.
  `W` and `w` are both 87). Sentences are grouped by TEST_SECTION_ID (15 per participant).
- Paper facts [V, CHI'18 "Sampling and Participants", "Materials", "Key-event Instrumentation", "Preprocessing", Table
  1]: 168,960 participants completed 15 sentences; ~810 keypresses per participant; sentences drawn from 1,525 (Enron
  mobile + Gigaword), 3 words to 70 characters; timestamps from JavaScript `Date.now()`, "expected precision on a
  regular computer is 10–15 ms", USB polling 10 ms; excluded error rate > 25% and IKI > 50 s (~12%); Table 1: physical
  keyboard 43.8%, laptop 54.15%, rest on-screen or small physical.
- Known quirks:
  - readme: "For some users, Keystrokes are not logged or not displayed correctly. The corresponding javascript
    keycode is used instead." [V]
  - The metadata header differs from the readme: it has `LAYOUT` (readme: KEYBOARD_LAYOUT) and no `AVG_KEYPRESS`
    column [V, first 1,609 rows]. KEYBOARD_TYPE values in those rows: full 842, laptop 729, on-screen 21, small 17
    [V], so touch/small keyboards must be filtered out.
  - 168,593 participant files vs 168,960 participants in the paper; difference not explained [V].
  - Shift is its own row (CMU folds Shift into `R`) [V, sample]. Rollover is common: in one sample file (participant
    100001, 658 rows) 441 of 643 within-sentence pairs have press before the previous release; 542 of 658 hold times
    are multiples of 8 ms (browser clock quantisation in that file) [V].
  - TypeNet describes keycodes as "integers between 0 and 255 according to the ASCII code" and the data as "more than
    5GB" [V, TypeNet Sec. 3-4.1]; the readme says JavaScript keyCode. Treat keycodes as JS keyCode.
- Similarity to CMU: medium-low. English transcribed sentences (~44 key rows per sentence in the one sample file),
  many users, few repetitions per text; same hardware class (physical keyboard), same raw signal.
- Verdict: **usable-with-caveats** — the brief's starting point, scripted, licence fits; caveats are keyboard-type
  filtering, keycode/letter recovery, and the free-ish text domain.

## Other candidates — short notes

**KeyRecs** — https://zenodo.org/records/7886743 ; Dias et al., Data in Brief 2023, doi:10.1016/j.dib.2023.109509
(PMC10474054). Zenodo API licence `cc-by-4.0` [V]. Files: fixed-text.csv 5,676,298 B, free-text.csv 25,402,938 B,
demographics.csv 3,629 B [V]. Article [V]: 100 recruited via Prolific, 99 kept; password `vpwjkeurkb` typed 2 sessions
x 100 = 200 times; 19,773 fixed-text rows; own equipment, custom MEAN-stack website; only computed latencies released;
clock resolution not stated. Header [V, first 1.5 KB]: `DU.v.v` (hold), then `DD/DU/UD/UU` per adjacent pair, seconds
with 3 decimals, `total time`; no Return key. Free-text rows are digraphs `key1,key2,DU.key1.key1,DD,DU,UD,UU`. The
brief excludes it as "precomputed features only"; note that for fixed text these columns determine `(key, hold,
flight)` exactly as CMU's do. Similarity to CMU: highest of all candidates (10-key random password, 200 repetitions,
two sessions). Verdict: usable-with-caveats (conflicts with the brief's raw-event criterion; needs the author's
decision).

*Correction after review (2026-12-03), verified on the first 800 kB of `fixed-text.csv`, 25,092 key pairs, no
exception:* the pair labels are permuted relative to the standard definitions (D = press, U = release, first letter
on key a, second on key b). The column labelled `DU` holds UD (release a to press b), `UU` holds DD, `DD` holds UU,
and `UD` holds DU. Conversion must use the identities, not the labels. Some rows break them (8 negative true-DU
values; the reviewer also found two values of about 2.16e6 s). Decision 005: KeyRecs is not Part 1 data.

**GREYC-Web** — backup page https://www.labri.fr/perso/rgiot/resources/webgreycdb/ (official site gone); Giot,
El-Abed, Rosenberger, IIHMSP 2012, arXiv:1207.0784. Page [V]: 118 users, 9,087 genuine, 10,043 impostor, 9,346 imposed
samples; per sample `p_raw_press.txt` / `p_raw_release.txt` (key code, timestamp) for login and password; user files
contain login, name, gender, age (PII risk); no licence or terms on the page. Paper [V, Sec. III-A]: JavaScript
`event.timeStamp`; keys with code < 48 are not tracked except tab, shift, space, ctrl, altgr; uncontrolled
keyboards/browsers; backspace clears the field. Not opened (22 MB). Similarity: high (short strings typed repeatedly).
Verdict: usable-with-caveats (no licence statement, PII fields, timer resolution unknown).

**CA-159 (Zenodo 20635546)** — https://zenodo.org/records/20635546 ; Ninawe et al. 2026, CC BY 4.0 [V]. README [V]:
159 users x 5 sessions, browser interface, one of 10 predefined paragraphs per session, events `{key, event:
press/release, time (ms), cursor, is_modifier, is_correct}`, keyboard_type laptop/external. Two session files read via
range requests [V]: 534 and 740 press/release pairs, integer ms, monotone times, 4-5 unmatched events per session,
mouse/pause events mixed in, key case can change between press and release (`S` pressed, `s` released). No
accompanying paper found. Similarity: medium (transcription, 5 sessions). Verdict: usable-now (caveat: unreviewed
release).

**GREYC 2009** — https://www.labri.fr/perso/rgiot/resources/greycdb/ ; Giot, El-Abed, Rosenberger, BTAS 2009 (HAL
hal-00432768). Page [V]: SQLite `keystroke.db` with raw press/release events, key code, timestamp; "must be used only
in a scholar research environment"; cite the paper. Paper [V, Sec. on the database]: 133 individuals, 7,555 captures,
5-107 per user, 100 users with > 60, two keyboards alternated. HEAD on `../../pub/keystroke.db` returned HTTP 403; not
retried with other clients. Verdict: usable-with-caveats (download currently refused; the author may check in a
browser).

**BB-MAS** —
https://ieee-dataport.org/open-access/su-ais-bb-mas-syracuse-university-and-assured-information-security-behavioral-biometrics
; Belman et al., arXiv:1912.02736. DataPort [V]: CC BY 4.0, "accessible to all logged in users", one 1.49 GB zip.
Paper [V, Sec. 3-4]: 117 subjects; desktop Dell KB212-B; task (a) two fixed texts (~112 characters) ten times each,
plus free-text tasks; `<ID> Desktop Keyboard.csv` columns EID, key, direction (0 press / 1 release), time (date-time
string, ms). Verdict: usable-with-caveats (manual login breaks the scripted-download requirement; zip mixes gait/swipe
data).

**neuroQWERTY MIT-CSXPD** — https://physionet.org/content/nqmitcsxpd/1.0.0/ [V]: 85 subjects (31 + 54), CSV columns
key, hold, release time, press time (seconds); capture resolution "3/0.28 (mean/std) ms"; Lenovo G50-70 laptop; ODC-By
1.0; 7.3 MB. Cohort is Parkinson's patients and controls. Verdict: usable-with-caveats (few users, clinical cohort,
free-ish text).

**EmoSurv** —
https://ieee-dataport.org/open-access/emosurv-typing-biometric-keystroke-dynamics-dataset-emotion-labels-created-using
[V]: 124 participants visited; columns User Id, Emotion Index, Index, Key Code, key Down, key Up, plus derived
latencies; "only trials using physical keyboards are accepted"; login required. Licence text conflicts: "Creative
Commons Attribution" field vs a grant "solely for Your non-commercial, educational, and research purposes" that
withholds redistribution. Repetitions per user not stated. Verdict: usable-with-caveats (low value).

**KeySense** — https://zenodo.org/records/23051212 [V]: 3,565 participants aged 50-80 (subset of ~104,000), 2,000
keystroke records each with hand (L/R/S), key column, hold time, latency; CC BY 4.0; 100.8 MB. No key identity.
Verdict: usable-with-caveats (only if the encoder can run without key labels).

**CMU LASER-2012** — https://www.cs.cmu.edu/~keystroke/laser-2012/ [V]: 20 subjects, hold and DD features with key
names (`Shift.t` style), seconds; no licence text found. The page states subject IDs "are unique and consistent across
all tasks" of the larger collection. 8 of its 20 IDs (s019, s021, s027, s033, s039, s040, s043, s046) also appear in
the benchmark CSV; under the brief's split rule s019 falls in eval, the other 7 in dev (computed from
the public CSV; no metric produced). Verdict: rejected (person overlap with CMU, 12 remaining subjects).

**Aalto mobile (typing37k)** — https://userinterfaces.aalto.fi/typing37k/ [V]: 37,370 volunteers; raw SQL 4.7 GB
zipped, processed 0.8 GB, CSV 5.6 GB (Content-Length 838,521,100 to 5,634,050,894 B); `tracked_data.json` [V]:
keystrokes table PRESS_TIME (keydown), RELEASE_TIME (keyup), KEYCODE, LETTER, plus log_data with KEY/CODE/TIMESTAMP.
Code licence MIT; no data licence clause found. Verdict: rejected (touchscreen, size, licence unclear).

**KVC** — https://sites.google.com/view/bida-kvc/ , GitHub `giuseppe-stragapede/Keystroke-Verification-Challenge` [V]:
data obtained after a Google Form and CodaLab sign-up; desktop dev 115,120 / eval 15,000 subjects, mobile dev 40,639 /
eval 5,000, `.npy` dictionaries of press time, release time, ASCII code; no data licence text found. The IEEE BigData 2023
KVC paper (arXiv:2401.16559) is linked from the KVC site as the same challenge [V]. Verdict: rejected (registration; no users beyond Aalto); useful
as a protocol reference.

## Prior work: deep embeddings trained on Aalto

**TypeNet** — Acien, Morales, Monaco, Vera-Rodriguez, Fierrez. "TypeNet: Deep Learning Keystroke Biometrics". IEEE
Transactions on Biometrics, Behavior, and Identity Science, 2021 (journal ref on the arXiv page); arXiv:2101.05570v3
[V].
- Input (Sec. 4.1): per keystroke 5 values: hold latency, inter-key latency (release to next press), press latency,
  release latency (seconds), keycode/255.
- Sequence length (Sec. 4.2): fixed M, truncated or zero-padded with masking; M in {30, 50, 70, 100, 150}.
- Model: 2 LSTM layers x 128, batch norm, dropout 0.5, recurrent dropout 0.2, 200,458 parameters, 128-d embedding.
- Training users (Sec. 4.4): desktop first 68,000 Aalto subjects (softmax: 10,000), remaining 100,000 for evaluation
  only; mobile 30,000 / 30,000. Losses: softmax, contrastive, triplet (margin 1.5), Adam lr 0.05, 200 epochs x 150
  batches x 512.
- Results (Table 2, p. 8; protocol Sec. 5.1: k = 1,000 test subjects, per-subject EER averaged, G enrolment
  sequences): desktop triplet 2.2% EER at M = 50, G = 5; 1.2% at M >= 70, G = 10; 4.5% at M = 70, G = 1.
  Cross-database without retraining (Table 4, p. 10): Buffalo free 7.6%, Buffalo transcribed 9.5%, Clarkson II 26.8%
  (17.2% with all data).
- Transfer to CMU: none; the paper does not evaluate on CMU or any fixed-text set [V, full-text search].
- Earlier conference version "TypeNet: Scaling up Keystroke Biometrics" (IJCB 2020, arXiv:2004.03627) [S].

**KVC paper** — Stragapede, Vera-Rodriguez, Tolosana, Morales, Damer, Fierrez, Ortega-Garcia. "Keystroke Verification
Challenge (KVC): Biometric and Fairness Benchmark Evaluation". arXiv:2311.06000v3 (the KVC website links an IEEE
Access version) [V].
- Features (Sec. VI-A): 5F = hold, inter-press, inter-release, inter-key, ASCII/255; 4F drops ASCII; 10F adds
  2nd/3rd-neighbour latencies; 11F = 10F + ASCII. Sequence length 150 (TypeNet), 50 (TypeFormer).
- Training (Sec. VI-B): KVC development set (115,120 desktop subjects), triplet loss, TypeNet validated on 400
  subjects.
- Protocol (Sec. III): per subject 5 enrolment sessions vs 10 genuine and 20 impostor sessions.
- Results (Table III, p. 8): desktop TypeNet 5F 6.76% EER global, 2.71% mean per-subject; TypeFormer 5F 12.95% /
  7.76%; mobile TypeFormer 10F 9.45% / 5.25%. No CMU evaluation.

**TypeFormer** — Stragapede, Delgado-Santos, Tolosana et al. "TypeFormer: Transformers for Mobile Keystroke
Biometrics". arXiv:2212.13075 [V]; venue not confirmed. Mobile Aalto, 30,000 training / 400 validation
subjects, triplet margin 1.0, Adam lr 0.001, 1,000 epochs (Sec. V-B); features hold, inter-key, press, release
latencies + ASCII (Sec. III, Fig. 3); 3.25% EER with 5 enrolment sessions of 50 keystrokes (abstract). CMU appears
only in the related-work table.

**Wahab et al.** — "Impact of Data Breadth and Depth on Performance of Siamese Neural Network Model: Experiments with
Three Keystroke Dynamic Datasets". arXiv:2501.07600v1, 2025 [V]. Trains Siamese models separately on Aalto, CMU and
Clarkson II; for CMU uses 41 train / 5 validation / 5 test subjects (Sec. 5.2) and reports 0.7% EER (Contributions).
Not a transfer study; its 5-subject test set is not comparable to our 17-person evaluation.

Finding: no source opened reports pre-training on Aalto and evaluating on CMU. This absence rests on
the searches above, not on an exhaustive review.

## Rejected candidates

- CMU LASER-2012 — 8 of 20 subject IDs overlap the CMU benchmark (one in eval): leakage risk.
- Aalto mobile (typing37k) and Aalto ITE typing dataset (Zenodo 12528163, 7.3 GB) — touchscreen, multi-GB.
- KVC / IEEE BigData 2023 KVC — registration required; data is a subset of Aalto.
- Buffalo (SUNY) — CUBS datasets page returned HTTP 403 to this client; email request per secondary sources [S].
- Clarkson I / II — `citer.clarkson.edu` pages now redirect to a UNC Charlotte URL that returns 404; email request to citer@clarkson.edu per secondary sources [S].
- BeiHang — paper (arXiv:1310.4485, Sec. 3.2) says download from mpl.buaa.edu.cn or email; host did not respond.
- HuMIdb — smartphone; licence must be signed by permanent staff and emailed (GitHub README) [V].
- Antal Android `.tie5Roanl` set — touchscreen; Sapientia page behind a bot check [U].
- BioIdent (Sapientia) — touchscreen swipes, no keystrokes [V].
- PROSODY (Banerjee et al., Stony Brook) — free composition, raw KeyDown/KeyUp with JS keycode, three ~12 MB archives, no licence stated, per-author sample count not documented [V].
- LSIA (Mendeley np9hhy6gt7, 94dwkbxf2d) — derived per-word features of Spanish free text; raw not offered [V].
- González liveness set (Mendeley mzm86rcxxd) — 1.35 GB, CC BY-NC 3.0, repackages KM/LSIA/PROSODY plus synthetic forgeries [V].
- KEasyLogger (Zenodo 6535004) — digraph times only, 17 users [V].
- Zenodo 13788622 "Keystroke Dynamics Data" — no description or documentation [V].
- Hugging Face `rokset3/keystrokes136M_normalized_features` and similar — derived Aalto features; use the original [V, API listing].
- Kaggle mirror "Large-Scale Human Typing Dataset (136M Keystrokes)" — found via Google Dataset Search; mirror of Aalto, Kaggle login needed; not opened [S].
- GREYC-NISLAB, Villani, and an IJCB keystroke-challenge dataset — no download page found [U].

## Recommendation

1. Use **Aalto 136M desktop** as the main pre-training source: filter KEYBOARD_TYPE to `full` and `laptop`, read
   participants directly from the zip (no 18.9 GB unzip), and pick a seeded participant subset whose size follows the
   training-cost measurement planned for Day 2.
2. If one CMU-like fixed-text source is wanted, the closest is **KeyRecs fixed-text** (random 10-key password, 200
   repetitions), but it needs an explicit decision against the brief's wording. The raw-event alternative with short
   repeated strings is **GREYC-Web**, at the cost of no licence statement and PII fields.
3. **CA-159** is the cleanest small add-on (raw events, CC BY 4.0, scripted) for a second free-ish text source and a
   parser edge-case test bed; it adds little scale.
4. Do not use CMU LASER-2012, mobile sets, or request-only sets.

## Open questions

1. KeyRecs: accept a feature-level source whose fixed-text columns reconstruct `(key, hold, flight)` exactly, given
   the brief rules it out?
2. Aalto keyboard filter: `full` + `laptop`, or `full` only?
3. How many Aalto participants (after measuring epoch time on a subset)?
4. Are sources without an explicit licence (GREYC-Web) or without a paper (CA-159) acceptable?
5. Are login-only sets (BB-MAS, EmoSurv) acceptable given the requirement for a scripted, rebuildable download?
6. Aalto logs Shift as its own key; CMU folds it into `R`. Which convention does the shared representation use?

## Sources (all opened 2026-12-03)

- Aalto 136M: https://userinterfaces.aalto.fi/136Mkeystrokes/ ; zip readme.txt, metadata header and `100001_keystrokes.txt` (range-read); paper https://userinterfaces.aalto.fi/136Mkeystrokes/resources/chi-18-analysis.pdf
- Aalto mobile: https://userinterfaces.aalto.fi/typing37k/ ; `resources/source_code.zip` (README.md, LICENSE, tracked_data.json, range-read); `data/csv_raw_and_processed.zip` listing and `log_data_header.csv`
- KeyRecs: https://zenodo.org/records/7886743 (API record, CSV headers); https://pmc.ncbi.nlm.nih.gov/articles/PMC10474054/
- GREYC: https://www.labri.fr/perso/rgiot/resources/greycdb/ ; https://hal.archives-ouvertes.fr/hal-00432768/file/keystroke_benchmark.pdf
- GREYC-Web: https://www.labri.fr/perso/rgiot/resources/webgreycdb/ ; https://arxiv.org/pdf/1207.0784
- CA-159: https://zenodo.org/records/20635546 (API record, README.docx, two session files)
- BB-MAS: IEEE DataPort page above; https://arxiv.org/pdf/1912.02736
- neuroQWERTY: https://physionet.org/content/nqmitcsxpd/1.0.0/
- EmoSurv: IEEE DataPort page above
- KeySense: https://zenodo.org/records/23051212 (API record, Readme.txt)
- CMU: https://www.cs.cmu.edu/~keystroke/ (DSL-StrongPasswordData.csv, IDs only); https://www.cs.cmu.edu/~keystroke/laser-2012/ (page, SessionMap.txt, file heads)
- KVC: https://sites.google.com/view/bida-kvc/ and /data ; https://github.com/giuseppe-stragapede/Keystroke-Verification-Challenge ; https://arxiv.org/pdf/2311.06000v3
- TypeNet: https://arxiv.org/abs/2101.05570 and PDF v3; TypeFormer: https://arxiv.org/pdf/2212.13075 ; Wahab et al.: https://arxiv.org/pdf/2501.07600
- BeiHang: https://arxiv.org/pdf/1310.4485 ; HuMIdb: https://github.com/BiDAlab/HuMIdb
- Clarkson: https://citer.clarkson.edu/?p=4082 and ?p=225 (redirect to 404); Buffalo: https://buffalo.edu/cubs/research/datasets.html (403)
- PROSODY: https://www3.cs.stonybrook.edu/~rbanerjee/project-pages/keystrokes/keystrokes.html ; https://sites.google.com/view/ritwik-banerjee/projects/past/deception-in-language
- Mendeley API: data.mendeley.com datasets mzm86rcxxd, np9hhy6gt7, 94dwkbxf2d; BioIdent: https://www.ms.sapientia.ro/~manyi/bioident.html
- Search aids: Zenodo API (`q=keystroke`, datasets), Hugging Face API (`search=keystroke`), Google Dataset Search, web search
