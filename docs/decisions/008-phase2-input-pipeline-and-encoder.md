# 008 — Phase 2 choices: scorer, input pipeline, encoder

- **Date:** 2026-12-03
- **Status:** accepted (2026-12-04); every item decided by the author, item 5 pending its D8 test
- **Phase:** encoder

## Question

Decision 007 fixes how external data is tested, but leaves open the choices every arm shares: how an
embedding becomes a score, what the encoder reads, and how it is trained. Each item is decided with
the five-question checklist: goal, information kept or lost, effect on
measurement, cost of reversal, one-sentence defence.

## 1. Scorer for all of Phase 2 — accepted (2026-12-03)

**Primary scorer:** mean Euclidean distance between the L2-normalised test embedding and each of the
subject's L2-normalised enrolment embeddings; score = − that mean. It decides every Phase 2 comparison.

**Diagnostic panel**, computed on every run, never used to select:
- cosine distance to the enrolment centroid;
- scaled Manhattan on the embedding (the baseline detector);
- MAP@R on the validation-half embeddings (scorer-free).

**Control row:** the primary scorer applied to the raw 31 features, standardised with training-half
statistics. Baseline → control row isolates the scorer; control row → encoder isolates the encoder.

| Option | For | Against |
| --- | --- | --- |
| **Mean Euclidean to each enrolment sample (chosen)** | Standard in keystroke embedding work (TypeNet, arXiv 2101.05570; KVC, arXiv 2401.16559); estimates no per-subject scale, so stable at k = 10 | Differs from the baseline detector; the control row covers that |
| Cosine to centroid | Standard in speaker verification (ECAPA, arXiv 2005.07143); cheap | Reduces enrolment to its mean |
| Scaled Manhattan | Same detector as the baseline | Estimates a per-dimension spread from 10 samples at k = 10 |

*Correction (2026-12-04, found in the review of decision 009):* the table's contrast between the chosen
scorer and "cosine to centroid" ("reduces enrolment to its mean") is wrong. For unit vectors,
mean_i ‖x − e_i‖² = 2 − 2 ‖ē‖ cos(x, ē): the primary scorer ranks one subject's attempts as centroid cosine
does (simulated within-subject Spearman ≥ 0.9998) and differs only by ‖ē‖, a per-subject tightness factor
that acts like a crude score normalisation in pooled metrics. The choice stands (it is what the cited
keystroke work uses), but the panel's centroid row is nearly redundant per subject.

Trained scorers (S-norm, PLDA, two-class) need a cohort or background set and belong to Phase 3.
No published controlled comparison of scorers on one keystroke embedding was found; the panel
provides one.

## 2. Enter — accepted by the pre-registered rule (2026-12-03): removed from every input

Enter ends every CMU attempt and gives three of the 31 features (`H.Return`, `DD.l.Return`,
`UD.l.Return`); it occurs 14 times in 12.4M Aalto keystrokes. With one-source batches it cannot act
as a source cue; the risk is that an encoder pre-trained without Enter meets it first on CMU.

**Experiment:** the baseline (scaled Manhattan) with and without the three Enter features on
dev-CV; candidate = 31 features, reference = 28 features; decision 002 rule.

**Rule (written before the run):**
- with Enter is **really better** (decision 002 rule passes) → Enter carries identity: keep it;
- otherwise (inconclusive) → remove Enter from every input, CMU and external.

**Prediction:** inconclusive, a drop of about 0.005 AUC without Enter. Reason: only 21 of the 31
features are independent and Enter contributes 2 of them.

**Evidence** (`docs/experiments.md`, entry "ablation-enter", commit `4b326d6`): with Enter minus
without, pooled AUC mean over k **+0.0031**, positive in 7 of 10 folds: **inconclusive**. The
prediction held. Per k: k = 10 +0.0002; k = 200 +0.0060, whose mean per-fold paired interval
[+0.0010, +0.0116] excludes zero. FNR@TNR99 is 0.016 better with Enter.

**Decision:** Enter is removed from every encoder input (CMU and external), as the rule says.

What we give up, stated so it is not hidden: at k = 200 Enter carries a small amount of identity
(about 0.006 AUC and 0.016 FNR@TNR99 for the baseline). Every encoder comparison against the
31-feature baseline therefore includes this small handicap. The baseline itself keeps all 31
features (the brief defines it). Consequence for decision 007: the conditional "Enter removed"
check is no longer needed; Enter is never out-of-distribution.

## 3. Clock grid — accepted (2026-12-03): Aalto users on an 8 ms grid are excluded

Facts (data cards): CMU uses an external timer at 0.1 ms; CA-159 records whole milliseconds and has
no user on an 8 ms grid; Aalto records whole milliseconds, and 660 of its 20,000 parsed users (3.3%)
have more than 90% of their holds on an 8 ms grid (`scripts/data_card_stats.py`, `clock_grid`: hold
in whole ms divisible by 8; a 1 ms user lands there about 12.5% of the time).

Within Aalto, the grid marks a device, not a way of typing, and a pre-trained encoder could learn it as
an identity cue that never transfers to CMU. The 1 ms against 0.1 ms difference is not a concern: its
rounding noise (about 0.3 ms standard deviation) is small against holds of about 100 ms.

**Decision:** Aalto users meeting the 8 ms rule are left out of every external role (pre-training and
the sanity gate), by a filter applied when the training data is loaded. The committed ID list is
unchanged; the filter and the number it removes are logged.

| Option | For | Against |
| --- | --- | --- |
| **Exclude the 660 grid users (chosen)** | Removes the cue at its source; one filter; easy to defend | Loses 3.3% of Aalto (about 15,470 train users remain) |
| Per-user dither (±4 ms on grid users) | Keeps every user | Adds a grid detector and seeded noise to the input path |
| Snap every source to a common 16 ms grid | Removes the cue completely | Blurs CMU's 0.1 ms timings for everyone to fix 3.3% of one source |
| Do nothing; rely on a diagnostic | Simplest | Leaves the shortcut open |

## 4. Window and input transform — accepted by the pre-registered rule (2026-12-03): clip, no log

**Window: 10 keystrokes.** With Enter removed (item 2) a CMU attempt is 10 keystrokes: 10 holds and 9
flights, the encoder's input. Evaluation is always on such attempts, so external windows are also 10
consecutive keystrokes inside one segment; shorter segments are not used (median segment length:
Aalto 15, CA-159 14).

**Facts** (seconds; CMU development subjects, all parsed external data): CMU hold p50 0.086, p99 0.18,
max 2.04; CMU flight p50 0.093, p99 0.94, max 25.9, 11.9% negative. External holds are masked above
0.5 s and external flights split above 5 s by the parser; CMU values are never filtered (decision 006).

**Options for the input transform** (applied identically to every source):
- (b) **clip:** hold to [0, 0.5] s, flight to [−0.5, 5] s, the parser's thresholds;
- (c) **clip + signed log:** (b), then `sign(x) · log(1 + |x| / τ)` with τ = 0.01 s, fixed in advance
  (about the browser clock's stated precision; not tuned). Relative differences become equal: a 20%
  slower key costs the same distance for fast and slow typists.
- Raw seconds were rejected without a run: single values 280 times the median dominate a network.

**Experiment:** the encoder's input without any learning. Each attempt's 19 values are transformed,
standardised with the training half's mean and standard deviation (validation subjects never enter
them), and scored with the primary scorer (item 1). Candidate (c), reference (b), decision 002 rule.
This arm is also the **control row** for the encoder: from it to the encoder only learning changes.

**Rule (written before the run):** (c) is used only if it is really better than (b); otherwise (b).

**Prediction:** (c) slightly better than (b) but inconclusive. The control row beats the baseline at
k = 10 and loses at k = 200: a per-subject scale is estimated well from 200 attempts, not from 10.

**Evidence** (`docs/experiments.md`, entry "transform", commit `07a9614`), pooled AUC, 10-fold mean:

| Arm | k = 10 | k = 200 | Mean over k |
| --- | --- | --- | --- |
| Baseline (31 raw features, scaled Manhattan) | 0.7924 | 0.9150 | 0.8537 |
| (b) clip, primary scorer (control row) | 0.8004 | 0.9262 | 0.8633 |
| (c) clip + signed log, primary scorer | 0.7857 | 0.9373 | 0.8615 |

- (c) − (b): −0.0018, positive in 4 of 10 folds: **inconclusive**. The two sizes pull apart: log
  loses 0.015 at k = 10 and gains 0.011 at k = 200.
- Control row − baseline: +0.0096, positive in 8 of 10 folds: passes the rule, with FNR@TNR99 0.092
  better. It is within 0.002 of the threshold, so by decision 002 the A/A test must be rerun with
  more pairs before it is called real. Until then: **provisionally real**.
  *Settled 2026-12-04 (decision 002, amendment 1):* the 200-pair A/A rerun raised the threshold to
  0.011, so the call is **inconclusive**. The control row remains the no-learning reference.

Predictions: the first half held (inconclusive). The second failed: the control row beats the
baseline at both sizes, not only at k = 10.

**Decision:** (b) clip, as the rule says. The control row (0.8633) is the bar an encoder must clear to
show that learning helps; the baseline (0.854) stays the bar for the whole system. The step from the
baseline to the control row changes several things at once (scorer, 19 inputs instead of 31,
clipping, population standardisation), so it is not attributed to any one of them.

*Amendment (2026-12-04, user's choice, before any encoder run):* the **encoder's** input is standardised by
type, not by position: one mean and standard deviation for all holds and one for all flights, fitted on the
training windows (CMU training half, plus external train users in external arms). A position has a fixed key
only on CMU; in free text it does not, so per-position statistics would mean different things in different
arms. Key differences are left to the key embedding. To keep the link "from the control row to the encoder
only learning changes", a second no-learning row with the same by-type standardisation is computed and
logged next to the control row.
Prediction (written before that row is run): by-type scaling loses each key's own scale, so the
long-tailed flights weigh more; the by-type row is 0.005-0.015 below the per-position control row
(10-fold mean pooled AUC over k), inconclusive or really worse. Either way it, not the per-position
row, is the "only learning changes" reference for the encoder.

## 5. Missing timings — accepted (2026-12-03): default below; each component stays only if the D8 test keeps it

**Facts.** Inside a window, missing holds are 0.06% (Aalto), 0.01% (CA-159), 0% (CMU); the
robustness test (brief Part 2) drops up to 50%. Without action the encoder would meet missing values
almost only at test time.

**Default:**
1. **Value + indicator.** A missing timing is set to 0 after standardisation (the population mean)
   and a per-timing indicator (1 = missing) is added: 19 values + 19 bits. Without the indicator, a
   filled value cannot be told from a typist who hit the mean exactly.
2. **Training-time masking.** Each training window drops every timing with probability q, with q drawn
   per window from U(0, 0.5), so training covers the test's range.

Evidence: zero fill + indicators was the best simple option in Lipton et al.
(arXiv 1606.04130) and Che et al. (arXiv 1606.01865); constant fill is consistent only if missing
values also occur in training (Josse et al., arXiv 1902.06931); dropping inputs in training gives
robustness to missing channels (ModDrop, arXiv 1501.00102). Che et al. warn that indicators can add
noise when missingness is unrelated to the label, as in our random drops. Hence the test.

| Option | For | Against |
| --- | --- | --- |
| **Zero fill + indicator + training masking (default)** | Best simple option in the literature; covers the test's range in training | Two components with indirect evidence; tested below |
| Zero fill only | Simplest | Filled = mean; never trained on missing values |
| Learned mask value | Supported as an imputation component (ReMasker, arXiv 2309.13793) | No evidence it beats an indicator for classification; more to explain |
| Fill with the subject's mean | Natural for a template | An encoder embeds one attempt; it has no subject mean |

**Pre-registered test** (step D8, with the CMU-only encoder A0, 3 seeds, dev-CV). Arms: default;
default without the indicator; default without training masking. Each validation half is scored with
a fraction p ∈ {0, 0.1, 0.2, 0.3, 0.5} of the 19 timings dropped at random in every **test** attempt
(enrolment stays clean; seeded). Metric: pooled AUC averaged over k and over p (area under the
robustness curve). Rule: a component stays only if removing it is really worse under decision 002;
otherwise the simpler arm wins. Guardrail: at p = 0 a kept component may not cost more than the
threshold.

**Prediction:** training masking really helps (large gain at p ≥ 0.2); the indicator is inconclusive
once masking is present, because the drops are random.

## 6. Batches — accepted (2026-12-03)

Training data after the grid filter (item 3), train users only: Aalto 15,462 users, 742,776
non-overlapping 10-keystroke windows (median 48 per user, 15 sentences); CA-159 124 users, 22,798
windows (median 186, 5 sessions); CMU 17 subjects per fold, 400 attempts each.

- Every batch holds one source (decision 005). A batch is P persons × K windows, so it holds both
  same-person and different-person pairs; a person's windows come from different units (sentences,
  sessions, attempts; decision 007).
- **A3 mixes sources in proportion to their windows:** about 3% of batches are CA-159. Every window is
  seen equally often, as if the sources were pooled, but no batch mixes them. Rejected: half and half
  (each CA-159 window would be seen about 33 times as often as an Aalto window, inviting memorisation
  of 124 people) and proportion to users (CA-159 at 0.8%, almost never seen). CA-159's own effect is
  measured by arm A2.
- **Within a source, persons are drawn with equal chance** (user's choice, 2026-12-04, before D2). This is
  the standard P×K sampler: the encoder learns from the number of identities, and a heavy typist does
  not dominate. Cost: a light typist's windows repeat more often. Within a person, K different units
  are drawn, then one window inside each unit. Only persons with at least K units can be drawn
  (CA-159 has 3-5 sessions per person, Aalto 14-15 sentences), so K above 3 drops CA-159 persons.

## 7. Number of Aalto users — accepted (2026-12-03): all 15,462 after the grid filter

Pre-training steps are fixed (decision 007), so the user count changes passes per user, not compute.
Fewer users are covered by the dose-response (124 and 1,000 users).

## 8. Encoder, key identity and loss — accepted (2026-12-04)



- **Encoder: bidirectional GRU, 2 layers × 64 units, embedding d = 64.** It applies the same reading
  rule at every position, so a habit learned from free text (Aalto) can be recognised anywhere in the
  CMU password. Evidence: TypeNet (arXiv 2101.05570) found little gain beyond 2 recurrent layers × 128
  units; the Type2Branch ablation (arXiv 2405.01088, single runs) found convolution-only clearly
  worse and one-directional recurrence worse. Rejected: an MLP over the 40 inputs (one weight per
  position: suits CMU's fixed keys but cannot carry position-free habits from free text); a 1D CNN
  (worse in the only ablation found).
- **Key identity: a small learned key embedding (8 dimensions).** Evidence is mixed: removing key codes
  cost 0.9% relative in Type2Branch and raised EER from 6.76% to 8.97% in the KVC re-benchmark (arXiv
  2311.06000). On CMU every attempt has the same keys, so it carries no identity there; text
  memorisation is prevented by positives from different sentences (decision 007).
- **Shifted: one bit per keystroke** (user's choice, 2026-12-04, before D2). The key embedding sees the
  physical key (`r` for both `r` and `R`); a separate bit says whether it was typed shifted. The
  vocabulary is fixed: 26 letters, 10 digits, 11 unshifted symbols, Space, Enter and UNK (50 keys).
- **Loss: prototypical** (Snell et al., arXiv 1703.05175): a person's prototype is the mean of a few
  of their embeddings; a new embedding must lie closer to its owner's prototype than to others'. It
  mirrors the test (template from enrolment, distance of a new attempt) and adds no margin to tune,
  so the tuning grid stays at learning rate × steps. Rejected for the first step: triplet (adds a
  margin; Musgrave et al., arXiv 2003.08505, found newer losses only marginally better than classic
  ones) and ArcFace or set losses (used by the KVC leaders, more to explain).
- *Amendment (2026-12-04, user's choice; decision 009 accepted 2026-12-04):* the loss is the **angular
  prototypical** form (Chung et al., arXiv 2003.11982, §2.2): one query per person, every prototype from
  the other K − 1 windows, cosine with learned scale and bias. Details and reasons: decision 009.
- **Dependency:** PyTorch, CPU build.

Untested in the literature: 10-keystroke sequences and fine-tuning on 17 identities. Prediction P14
(plan) stands: the CMU-only encoder does not beat the control row.

## 9. E1, the linear embedding (D4) — accepted (2026-12-04, user's choices, before any run)



- **Method: WCCN** (within-class covariance normalisation; Hatch et al. 2006; Dehak et al. 2011, Eq. 13-14).
  On a fold's training half: W = mean over subjects of each subject's covariance around its own mean;
  embedding x → (x − m)·B with B Bᵀ = W⁻¹ (Cholesky), m the training mean. No setting to tune.
- **Input: the 19 encoder inputs** (10 holds, 9 UD flights, clipped; no Enter, item 2), standardised per
  position on the training half. The 31 raw features were rejected: Enter is out of every encoder input,
  and their rank is 21 (DD = H + UD), so W would be singular. On the 19 inputs W is well conditioned
  (fold 0 training half: condition number 13.4), so no shrinkage.
- **Second step, one change: LDA − WCCN.** LDA = WCCN followed by keeping the directions in which the
  training subjects' means spread most (eigenvectors of the whitened between-subject covariance), **all
  C − 1** of them (16 on a fold). It drops 3 of 19 directions. No setting to tune.
- **Reference for "only learning changes":** the per-position no-learning row (0.8633). Without shrinkage
  WCCN and LDA give Mahalanobis-type distances, which do not depend on column scaling. The baseline and
  the by-type row are reported next to it.
- **Deterministic:** no seeds; decision 002's A/A threshold (0.011, 8 of 10 folds) applies as it stands.

**Predictions (written before the run):**
- **P13 (plan, unchanged):** E1 beats the baseline at k = 10, not at k = 200 (inconclusive overall).
  Read per k, descriptively: "beats at k" means the per-k 10-fold mean difference exceeds 0.011 and is
  positive in at least 8 of 10 folds.
- **P13b:** LDA − WCCN is inconclusive, with a point estimate within ±0.005. Reason: the 3 dropped
  directions are chosen from only 17 subject means, so for new people they hold some noise and some
  identity in unknown proportion.
- **P13c (reason behind P13):** WCCN − per-position control row is larger at k = 10 than at k = 200, because
  the pooled covariance stands in for what 10 enrolment attempts cannot estimate.

**Result (2026-12-04, `docs/experiments.md`, entry "linear", run at commit `4fcb7c7`):**

| Comparison (pooled AUC, 10-fold mean over k) | Difference | Folds positive | k = 10 | k = 200 | Verdict |
| --- | --- | --- | --- | --- | --- |
| E1 WCCN − per-position control row | +0.0389 | 10 / 10 | +0.0602 | +0.0175 | **real** |
| E1 WCCN − baseline | +0.0485 | 10 / 10 | +0.0683 | +0.0286 | **real** |
| E1b LDA − E1 WCCN | −0.0036 | 1 / 10 | −0.0039 | −0.0033 | inconclusive |

E1 (WCCN) pooled AUC: 0.8607 (k = 10), 0.9436 (k = 200), 0.9022 mean; EER and FNR@TNR99 both improve.
**Decision:** E1 = WCCN is the system's bar from now on; LDA is not kept (inconclusive, the simpler WCCN
stays). P13 failed at k = 200 (E1 beats the baseline there too); P13b and P13c held.
An independent auditor who saw only the code found no leakage (validation and evaluation subjects cannot
reach any fitted quantity; checked by perturbing them) and confirmed the WCCN/LDA algebra against SciPy and
scikit-learn. One reading note from the audit: "E1 − baseline" changes the inputs (31 → 19), the scorer and
the transform together; only "E1 − control row" isolates learning.

**Post-hoc control, shuffled labels (user's request, 2026-12-04, after the result; prediction written before
its run).** Question: does WCCN's gain come from knowing who typed what, or only from undoing the correlation
between columns? Arm: WCCN fitted with the training subjects' labels randomly permuted across the training
attempts (`default_rng(0)` per fold). With random "classes", W becomes about the total covariance, so this arm is
close to PCA whitening of the training half. Being post-hoc, it can explain E1's result but not change it.
- **Prediction:** WCCN − shuffled is really better (> 0.011, at least 8 of 10 folds): identity labels matter.
  Shuffled − per-position control row lies in [−0.02, +0.01], inconclusive or worse: whitening by the total
  covariance also shrinks the directions in which people differ most.
- **Result (`docs/experiments.md`, entry "linear-shuffled", commit `f201994`): the prediction failed.**
  Shuffled − control row +0.0341 (10 / 10, real); WCCN − shuffled +0.0048 (6 / 10, inconclusive; k = 10
  +0.0140, k = 200 −0.0044). Most of E1's gain comes from decorrelating the 19 inputs with the training half's
  covariance, which needs no labels; identity labels add an amount below the noise floor. E1 stays the bar
  (post-hoc results do not change it), but the report must not say that E1's gain comes from learning who is
  who. Follow-up, not run: whether the gain is decorrelation of holds with flights (structure of the timing
  vector) rather than anything about people.
