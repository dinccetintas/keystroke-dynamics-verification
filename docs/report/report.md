# Keystroke verifier for unseen people

<p class="standfirst">I built a verifier that decides, from how someone types the CMU password, whether an attempt
comes from the claimed person. On 17 people it never saw, it beats the required baseline: AUC 0.951 against 0.900
with k = 200 enrolment attempts, and 0.845 against 0.776 with k = 10 (AUC is the chance that a genuine attempt
outscores an impostor's). The final model is linear and uses no external data; pre-training a recurrent network on
public keystroke data brings it to the same level, not past it. I made every choice on development people and ran
the evaluation once, after freezing the system in git.</p>

<div class="keybox">

The brief scores two operating points. At the **usability point** the system accepts 95% of genuine attempts and I
count the impostors who get in (FPR@TPR95). At the **security point** it lets in at most 1% of impostors and I count
the genuine attempts it rejects (FNR@TNR99).

| Evaluation, 17 unseen people | k = 10 | k = 200 |
| --- | --- | --- |
| AUC gain over baseline (95% CI) | +0.070 [+0.004, +0.144] | +0.051 [+0.028, +0.080] |
| Genuine attempts rejected, security point | 88% (baseline 99%) | 49% (baseline 75%) |
| Impostors let in, usability point | 60% (baseline 57%) | 23% (baseline 41%) |

With 10 enrolment attempts the model ranks better than the baseline but is no better at the usability point. It is
a risk signal for a second factor, not a password. Two of my four pre-registered predictions partly failed: the
usability threshold drifted on new people, and the model falls below the baseline when half the timings are missing.

</div>

<figure class="full">
<img src="figures/pipeline.svg" alt="The approach in four stages">
<figcaption><b>Fig. 1 | The approach in four stages.</b> (1) The brief's split keeps 17 people locked; Part 1 data
only pre-trains a GRU, which I tested and did not keep. (2) The embedding E1 is fitted once on the 34 development
people (blue). (3) A user's template is their k stored attempts; a new attempt is scored by its distance to the
nearest one. (4) Every choice is made on development folds under a fixed rule, then the system is frozen and
evaluated once.</figcaption>
</figure>

**How I made decisions.** Every choice was made on 10 development folds, each training on 17 people and validating
on the other 17, one change at a time. Before each experiment I wrote down a prediction and the rule that would
decide it: keep a change only if it raises the mean AUC over the folds by more than 0.011 and helps in at least 8 of
10. The 0.011 is three standard deviations of an A/A test, two copies of the same system that differ only by chance;
for GRUs the bar is the larger of 0.011 and three seed standard deviations. Ties go to the simpler model. Each choice
is written up as a decision record (`docs/decisions/`), and the data loader refused evaluation people until the
freeze record was committed and tagged.

## Part 1. Public keystroke data

**Find and fetch.** I screened about 30 public datasets (`docs/dataset_survey.md`) against the brief's test: raw
key, press and release events, a scriptable download and a usable licence. Two passed and I used both. `make
data-external` downloads them and checks their sha256 checksums (`data/checksums.sha256`); raw data is not committed.

<p class="tablecap"><b>Table 1 | What I found and what I used.</b></p>

| Dataset | Raw events | Used | Reason |
| --- | --- | --- | --- |
| Aalto 136M (desktop) | yes | **yes**: 15,462 training typists | Scripted, research licence; physical QWERTY only |
| CA-159 (Zenodo) | yes | **yes**: 124 training typists | CC BY 4.0; 5 sessions per person, like CMU |
| KeyRecs | no | no | Precomputed timing features only |
| GREYC-Web | yes | no | No licence stated; personal data in the files |
| CMU LASER-2012 | partly | no | 8 of its 20 people are CMU subjects: leakage risk |
| Buffalo, Clarkson II, BeiHang | — | no | On request by email, or host unreachable |
| Aalto mobile, HuMIdb | yes | no | Touchscreens, not physical keyboards |

**Parser.** One parser turns Aalto, CA-159 and CMU rows into the same per-keystroke records (key, hold, flight), so
one encoder reads all sources. Every rule counts what it changes, and the data cards report the counts.

<p class="tablecap"><b>Table 2 | How the parser handles the brief's five messy cases.</b> Each rule is tested in
<code>tests/</code>.</p>

| Case | Rule |
| --- | --- |
| Overlapping keys | Kept as a negative flight; press and release paired per key, first in, first out |
| Shift and other modifiers | Shift flags the keys typed under it, as in CMU; Ctrl/Alt/Meta shortcuts are removed |
| Press or release missing its pair | Orphan release dropped; orphan press kept, its hold and next flight missing |
| Auto-repeat, implausible timings | Repeats of a held key ignored; hold over 0.5 s set missing; pause over 5 s splits the text |
| Missing key labels | Recovered from the JavaScript keycode; unknown codes kept as `UNK` with their timings |

**Data cards** (`docs/data_cards/`). The external sets differ from CMU in three ways that matter. They are
transcribed sentences, not one repeated password. Their clocks are browser milliseconds (Aalto's paper quotes 10–15
ms precision, and the 3.3% of Aalto users on an 8 ms grid were removed), against CMU's ±0.2 ms. And Aalto has one
session per person. This is why I used them only for pre-training, and why I tested robustness to coarse clocks.

## Part 2. Embedding

**Few identities.** 34 development people, 17 per training fold, are few for learning an embedding. I tried five
levers against the same folds and the same bar.

<p class="tablecap"><b>Table 3 | What helped with few identities (development data).</b> Differences in pooled AUC,
mean over k = 10 and 200.</p>

| Lever | Result | Verdict |
| --- | --- | --- |
| A simple model: linear WCCN on 19 timings (E1), not a GRU | E1 +0.049 over the baseline (10/10 folds); a GRU on CMU alone −0.009 | **Kept: E1** |
| External data: pre-train the GRU on Aalto and CA-159 (A3) | +0.048 over the same GRU without it (10/10 folds, 3/3 seeds); a tie with E1 (−0.0095) | Helps the GRU; E1 is simpler |
| More external people (124 → 1,000 → all Aalto) | No further gain; either source alone, from 124 people up, gives all of it | Scale is not the limit |
| Shuffled identity labels, as a control | WCCN keeps +0.034 of its +0.039 gain; the GRU about +0.028 of its +0.048 | Most of the gain is decorrelating timings |
| Masking timings in training (augmentation) | Costs 0.013–0.016 clean AUC; pays off only at 50% missing | Dropped |

**Model selection without leakage.** Every fit, cohort and background set came from the training half of a fold; a
test checks that changing every validation attempt leaves them unchanged. Evaluation people were never loaded before
the freeze.

<figure class="w80">
<img src="figures/d9_k200.svg" alt="Genuine and impostor distances, k = 200">
<figcaption><b>Fig. 2 | E1 separates genuine from impostor attempts better than the baseline.</b> Distance from
each test attempt to the claimed person's enrolment attempts (k = 200) for the 34 development people, each scored
once while held out; the pre-trained GRU (A3) is shown for comparison. Genuine: violet; impostor: red; each curve is
normalised to its own area. Overlap: 0.25 for E1 against 0.32 for the baseline (k = 10: 0.46 against
0.54).</figcaption>
</figure>

<figure class="side wide">
<img src="figures/robustness.svg" alt="Robustness">
<figcaption><b>Fig. 3 | Missing timings are the weak point.</b> Pooled AUC on the 17 evaluation people, mean over k
= 10 and 200, when test timings are removed (a) or jittered (b); enrolment stays clean.</figcaption>
</figure>

**Robustness.** I perturbed only the test attempts of the evaluation people, three random draws per level (Fig. 3).
With half the timings missing, the final model's AUC (0.784, mean over k) falls below the baseline's (0.802): E1
fills a gap with the population mean, which pulls the attempt away from its owner, while the baseline simply skips
it. Under 20 ms of noise it stays above the baseline but loses slightly more (−0.106 against −0.091); on development
data it lost less. A 16 ms clock grid, coarser than browser precision, costs under 0.01 AUC.

## Part 3. Verifier

**Baseline.** My scaled Manhattan detector reproduces Killourhy and Maxion under their own protocol on the 34
development people: mean equal error rate 0.091 against their 0.096.

**One-class against two-class.** I compared the verifiers on E1 one change at a time (Table 4).

<p class="tablecap"><b>Table 4 | Verifiers on development data.</b> Pooled AUC at k = 10 / k = 200 / mean.</p>

| Verifier | AUC | Verdict |
| --- | --- | --- |
| Scaled Manhattan baseline, raw 31 timings | 0.792 / 0.915 / 0.854 | Reference |
| Mean distance to the enrolment attempts (V0) | 0.861 / 0.944 / 0.902 | Starting point |
| Distance to their centroid (V1a) | 0.865 / 0.956 / 0.910 | +0.008, under the bar |
| **Distance to the nearest enrolment attempt (V1b)** | **0.860 / 0.966 / 0.913** | **Kept**: +0.011, 9 of 10 folds |
| Per-person scaled distance, shrunk to the population | 0.801 / 0.902 / 0.851 | −0.062 |
| Two-class: logistic regression against 17 development people | 0.867 / 0.953 / 0.910 | Tie on AUC, worse tail |
| V1b with S-norm (best score normalisation) | 0.873 / 0.968 / 0.921 | +0.0075, under the bar |

I kept the one-class nearest-attempt verifier. The two-class model tied on AUC but rejected more genuine attempts at
the security point (0.90 against 0.77 at k = 10), and in production the impostors are not the development people it
learned to push away. V1b's step sat at the bar, so a dedicated A/A test set the bar for that step at 0.007. Its gain
is all at k = 200, where one stored attempt was usually typed on a similar day. Scaling each embedding to unit length
matters most: without it AUC drops by 0.12.

## Part 4. Evaluation on 17 unseen people

<figure class="w80">
<img src="figures/roc.svg" alt="ROC curves">
<figcaption><b>Fig. 4 | The final model accepts more genuine attempts at every impostor rate.</b> Pooled ROC curves
of the two delivered <code>scores.csv</code> files, impostors accepted on a log axis. Dashed lines: the two operating
points. Hollow markers: where the thresholds I froze on development data landed.</figcaption>
</figure>

<p class="tablecap"><b>Table 5 | Scorer output, pooled (one threshold for all people).</b> 95% subject-bootstrap
intervals (2,000 resamples of the 17 people). Per-subject views and the GRU seeds: <code>docs/report/tables/</code>.</p>

| Model | k | AUC | FPR@TPR95 | FNR@TNR99 | EER |
| --- | --- | --- | --- | --- | --- |
| Baseline | 10 | 0.776 [0.687, 0.861] | 0.566 [0.399, 0.696] | 0.994 [0.909, 0.999] | 0.287 [0.205, 0.367] |
| Baseline | 200 | 0.900 [0.850, 0.938] | 0.413 [0.290, 0.540] | 0.750 [0.575, 0.887] | 0.180 [0.130, 0.236] |
| **Final (E1 + V1b)** | 10 | **0.845 [0.766, 0.907]** | 0.599 [0.361, 0.729] | 0.881 [0.808, 0.928] | 0.233 [0.163, 0.311] |
| **Final (E1 + V1b)** | 200 | **0.951 [0.923, 0.971]** | 0.231 [0.136, 0.369] | 0.493 [0.380, 0.607] | 0.121 [0.090, 0.158] |

At k = 200 the final model accepts about twice as many genuine attempts as the baseline when 1% of impostors get in
(Fig. 4). At k = 10 the curves meet near the usability point, so the gain there is in ranking. **With and without
Part 1 data:** the GRU without it (A0, 5 seeds) reaches AUC 0.774 at k = 10 and 0.896 at k = 200; pre-trained (A3,
3 seeds) it reaches 0.844 and 0.943, a gain of +0.071 and +0.047 whose paired interval excludes zero for 5 of 6 seed
pairs. That is the final model's level (0.845, 0.951), not beyond it, as on development data.

**Hard people (post hoc, descriptive).** The same people are hard for both models (rank correlation 0.81 at
k = 200). At k = 200 the hardest are the fastest typists: AUC rises with typing time (Spearman +0.78, p ≤ 0.001,
Fig. 5), which survives a correction for the 20 correlations I tried; at k = 10 the link is weaker (ρ ≈ 0.6) and
does not. Their errors are spread over many impostors: the worst one causes 12–31% of their misranked pairs, against
30–69% for the five easiest. My guess beforehand, that they drift most in speed, was wrong. These few people set the
interval widths: removing the four hardest moves pooled AUC by +0.067 at k = 10 and +0.019 at k = 200.

**Thresholds.** I froze both thresholds on development data. The security threshold held on new people (0.56% and
0.67% of impostors let in) while rejecting 92% (k = 10) and 57% (k = 200) of genuine attempts. The usability
threshold accepted 91.5% and 92.3% of genuine attempts instead of 95%, so it needs recalibrating per population.

<figure class="w42">
<img src="figures/subjects.svg" alt="Per-subject AUC">
<figcaption><b>Fig. 5 | The fastest typists are the hard cases.</b> One person per vertical pair, k = 200: grey
baseline, blue final model. Dark: the five hardest, all typing the password in 1.9–2.2 s.</figcaption>
</figure>

## What did not work, and what I would ask next

Tables 3 and 4 show what I dropped; LDA instead of WCCN and conditional-mean filling were also inconclusive (full
log: `docs/experiments.md`). Next, two questions on generalising to new people:

1. **Can more people, real or synthetic, teach the embedding identity rather than decorrelation?** Shuffled labels
   keep most of WCCN's gain and more Aalto typists added nothing, so sentence data does not teach what separates
   people on one password. I would test fixed-text sets with many typists (KeyRecs: 99 people, one password typed
   200 times), synthetic users that give real timings new speed and rhythm profiles, and password-length windows cut
   from Aalto sentences. Success: a larger gap over shuffled labels and better results for the fastest typists.
2. **Which embedding and classifier generalise best?** A small metric-learning network on the 19 timings (triplet or
   ArcFace loss) started from WCCN, WCCN on the pre-trained GRU, and their fusion; as verifiers, a one-class SVM, a
   shrunk Gaussian density, and a two-class model with thousands of Part 1 people as background instead of 17. Same
   folds and bar, with k = 10 and the fastest typists reported separately.

## Part 5. Path to production

**How it would run.** The login page sends the key-down and key-up times of the password with the login. The server
embeds them and measures the distance to the user's stored attempts: above the threshold the login goes through;
below it, the user is asked for a one-time code. It never blocks anyone alone: at the frozen security threshold it rejects 57% of genuine attempts (k = 200), and NIST SP 800-63B (rev. 4, §3.2.3) allows biometrics only within multi-factor authentication. Scoring runs on the server: a browser-side score
can be faked.

**Enrolment.** I would start scoring after 10 logins (AUC 0.845) but send every low score to the one-time code until
about 200 attempts are stored (AUC 0.951). A template holds the stored embeddings,
19 numbers per attempt (about 15 KB at 200), not raw timings. *Proposal, untested:* add each login confirmed by a
one-time code and drop the oldest beyond 200, so the template follows the user's drift; never add an attempt accepted
on the keystroke score alone, so an impostor who gets through once cannot shift it.

**Choosing the threshold.** I would give the fraud team the ROC curve (Fig. 4) and the cost of each error: a false
reject costs a one-time code and some friction, a false accept costs a fraud. The security
threshold set in advance held on new people and the usability threshold drifted by about 3 points, so I would fix
the first offline and recalibrate the second on each population's confirmed logins. One global threshold keeps scores
comparable; per-user normalisation did not clear my bar.

**Missing timings, monitoring and retraining.** Before launch I would score only the observed timings and send
attempts with too many gaps to the one-time code. I would track the acceptance of logins later confirmed as genuine, the share of attempts with missing timings, the device and browser mix, and false rejects
among fast typists. A retrain is due when confirmed-genuine acceptance leaves its band for a week, or for a new device
class, keyboard layout or password, since E1 is fitted to one password's 19 timings.

**Risks.** Typing rhythm can be imitated (Tey, Gupta and Gao, NDSS 2013) and a recorded timing vector can be
replayed. *Proposal:* flag attempts that nearly copy a stored attempt or are too regular for a human, rate-limit, and
keep the one-time code for high-value actions. Keystroke timings used to confirm identity are biometric data under
the GDPR (Art. 4(14) and 9): they need explicit consent or another Art. 9 ground, a data protection impact assessment
(Art. 35), and no adverse decision made by the model alone (Art. 22), which the one-time-code path provides. Stored
embeddings are biometric data too: encrypted, deleted when the account closes. My reading, for legal review, is that
verification which only confirms a claimed identity falls outside the AI Act's high-risk biometrics (Annex III 1(a)).

## Time spent and use of AI assistants

About 7 h 30 min of active work, plus about 8 h of unattended GRU training. An AI coding assistant (Claude Code)
wrote most of the code and first drafts; I set the plan, the protocol and the decision rules.
