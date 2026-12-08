"""The verifier ladder of decision 018: arms on E1, their development-only context, and the rules.

``build_context`` fits E1 on the training subjects and embeds the cohort attempts, the two-class
background and the cohort enrolments, all from training subjects (``keystroke.eval.cohort``
refuses any validation or evaluation subject). ``raw_fit`` returns a ``score_group``-ready fit on
the 31 CMU timing columns for an arm name (``V0`` .. ``V3``, optionally ``+z``, ``+t``, ``+s``).
The same code builds a development fold's system and the final system, so a rehearsal on a
development fold reproduces that fold's numbers.

The decision rules are decision 002's comparison applied in decision 018's order:

- ``champion``: stage A; a candidate replaces the incumbent only if really better; ties keep it.
- ``decide``: one comparison. A difference within ``BORDER`` of the threshold stops the ladder
  (``BorderlineError``) unless an A/A threshold for that comparison is supplied (decision 018,
  item 6, after decision 002's rule for near-threshold results).
- ``choose_norm``: stage C; the simplest real mode wins (Z, T, S); a more complex one replaces it
  only if really better than it.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from keystroke.data.cmu import TIMING_COLUMNS
from keystroke.eval.cohort import background_rows, cohort_enrolment_rows, cohort_rows
from keystroke.eval.compare import THRESHOLD, Comparison, compare_arms
from keystroke.eval.protocol import ENROLL_KS
from keystroke.eval.scoring import Fit
from keystroke.models.e1 import E1
from keystroke.verify.embedding import CentroidCosine, MeanEuclidean, transformed_fit
from keystroke.verify.normalise import MODES, normalised_fit
from keystroke.verify.oneclass import N0, CentroidEuclidean, NearestNeighbour, shrunk_fit
from keystroke.verify.twoclass import two_class_fit

ONE_CLASS: dict[str, Fit] = {
    "V0": MeanEuclidean.fit,
    "V1a": CentroidCosine.fit,
    "V1b": NearestNeighbour.fit,
    "V2a": CentroidEuclidean.fit,
    "V2b": shrunk_fit(N0),
    "V2c": shrunk_fit(0.0),
}
STAGE_A = ("V1a", "V1b", "V2a", "V2b")  # fixed order (decision 018, item 7)
PARENT = {"V1a": "V0", "V1b": "V0", "V2a": "V1a", "V2b": "V2a", "V2c": "V2b"}
BORDER = 0.002  # decision 002: a result this close to the threshold needs an A/A rerun first


class BorderlineError(RuntimeError):
    """A deciding comparison lies within ``BORDER`` of the threshold and has no A/A threshold."""

    def __init__(self, candidate: str, reference: str, difference: float) -> None:
        """Name the comparison that stopped the ladder."""
        super().__init__(
            f"{candidate} minus {reference} = {difference:+.4f}, within {BORDER} of {THRESHOLD}: "
            "run the A/A test on the reference arm (decision 018, item 6) before the call."
        )
        self.candidate = candidate
        self.reference = reference


@dataclass
class Context:
    """E1 fitted on training subjects, with their cohort and background, embedded."""

    e1: E1
    cohort: np.ndarray  # embedded cohort attempts
    background: np.ndarray  # embedded background attempts
    background_subject: np.ndarray
    cohort_enrolment: dict[tuple[str, int], np.ndarray]  # (training subject, k) -> embedded rows


def build_context(table: pd.DataFrame, train: Collection[str], val: Collection[str]) -> Context:
    """Fit E1 on ``train``'s attempts and embed their cohort, background and enrolments.

    Raises:
        ValueError: a subject of ``val`` would take part in fitting, cohort or background.

    """
    if set(train) & set(val):
        raise ValueError("A validation subject is among the training subjects.")
    rows = table[table["subject"].isin(train)]
    e1 = E1.fit(rows[TIMING_COLUMNS].to_numpy(), rows["subject"].to_numpy())
    cohort = cohort_rows(table, train, val)
    background = background_rows(table, train, val)
    enrolment = {
        (s, k): e1(cohort_enrolment_rows(table, s, k, train, val)[TIMING_COLUMNS].to_numpy())
        for s in sorted(set(train))
        for k in ENROLL_KS
    }
    return Context(
        e1=e1,
        cohort=e1(cohort[TIMING_COLUMNS].to_numpy()),
        background=e1(background[TIMING_COLUMNS].to_numpy()),
        background_subject=background["subject"].to_numpy(),
        cohort_enrolment=enrolment,
    )


def base_fit(arm: str, ctx: Context, exclude: str | None = None) -> Fit:
    """Return an arm's fit on embeddings; V3's background drops ``exclude``'s rows.

    Raises:
        KeyError: ``arm`` is not an arm of decision 018.

    """
    if arm == "V3":
        return two_class_fit(ctx.background[ctx.background_subject != exclude])
    return ONE_CLASS[arm]


def cohort_templates(arm: str, ctx: Context) -> dict[int, list]:
    """T-norm's cohort templates per k: each training subject's own template for the same k."""
    subjects = sorted({s for s, _ in ctx.cohort_enrolment})
    return {
        k: [base_fit(arm, ctx, exclude=s)(ctx.cohort_enrolment[(s, k)]) for s in subjects]
        for k in ENROLL_KS
    }


def embedding_fit(name: str, ctx: Context) -> Fit:
    """Return the fit on embeddings for ``name`` = ``arm`` or ``arm+mode``."""
    arm, _, mode = name.partition("+")
    if not mode:
        return base_fit(arm, ctx)
    templates = cohort_templates(arm, ctx) if mode != "z" else {}
    return normalised_fit(base_fit(arm, ctx), mode, ctx.cohort, templates)


def raw_fit(name: str, ctx: Context) -> Fit:
    """Return a ``score_group`` fit on the 31 CMU timing columns: E1, then the arm."""
    return transformed_fit(embedding_fit(name, ctx), ctx.e1)


@dataclass(frozen=True)
class Step:
    """One deciding comparison, the threshold it used and whether the candidate won."""

    candidate: str
    reference: str
    threshold: float
    comparison: Comparison

    @property
    def wins(self) -> bool:
        """True only for a real difference (guardrails included)."""
        return self.comparison.verdict == "real"


def decide(
    metrics: Mapping[str, pd.DataFrame],
    candidate: str,
    reference: str,
    aa_thresholds: Mapping[str, float],
) -> Step:
    """Compare ``candidate`` with ``reference`` by decision 002, stopping near the threshold.

    ``aa_thresholds`` maps ``"candidate|reference"`` to a threshold from an A/A test on the
    reference arm; it replaces 0.011 for that comparison only.

    Raises:
        BorderlineError: the difference is within ``BORDER`` of 0.011 and no A/A threshold exists.

    """
    key = f"{candidate}|{reference}"
    if key in aa_thresholds:
        threshold = aa_thresholds[key]
        return Step(
            candidate,
            reference,
            threshold,
            compare_arms(metrics[candidate], metrics[reference], threshold),
        )
    c = compare_arms(metrics[candidate], metrics[reference])
    if abs(c.mean_difference - THRESHOLD) <= BORDER:
        raise BorderlineError(candidate, reference, c.mean_difference)
    return Step(candidate, reference, THRESHOLD, c)


def champion(
    metrics: Mapping[str, pd.DataFrame], aa_thresholds: Mapping[str, float]
) -> tuple[str, list[Step]]:
    """Stage A: return the one-class winner and every deciding step, in order."""
    incumbent, steps = "V0", []
    for candidate in STAGE_A:
        step = decide(metrics, candidate, incumbent, aa_thresholds)
        steps.append(step)
        if step.wins:
            incumbent = candidate
    return incumbent, steps


def choose_norm(
    metrics: Mapping[str, pd.DataFrame], arm: str, aa_thresholds: Mapping[str, float]
) -> tuple[str, list[Step]]:
    """Stage C on ``arm``: return the chosen mode (or ``"none"``) and every deciding step."""
    chosen, steps = "none", []
    for mode in MODES:
        step = decide(metrics, f"{arm}+{mode}", arm, aa_thresholds)
        steps.append(step)
        if not step.wins:
            continue
        if chosen == "none":
            chosen = mode
            continue
        better = decide(metrics, f"{arm}+{mode}", f"{arm}+{chosen}", aa_thresholds)
        steps.append(better)
        if better.wins:
            chosen = mode
    return chosen, steps
