"""Score normalisation with a development cohort (decision 018, stage C; wiki 03).

For a raw score ``s`` of attempt ``x`` against template ``t``:

- **Z-norm** ``(s - mu_t) / sd_t``: ``mu_t``, ``sd_t`` are ``t``'s scores of the cohort attempts,
  computed once per template. An increasing affine map per template, so one subject's ranking,
  and hence per-subject AUC, cannot change (P47).
- **T-norm** ``(s - mu_x) / sd_x``: ``mu_x``, ``sd_x`` are ``x``'s scores against the cohort
  templates built for the same enrolment size, computed per attempt.
- **S-norm**: the mean of the Z- and T-normalised scores.

Standard deviations are population ones (``ddof = 0``). The enrolment size is read from the
number of enrolment points, which the protocol fixes at 10 or 200. Cohort attempts and cohort
templates must already be in the space the wrapped ``fit`` works in (embeddings, for E1).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from keystroke.eval.scoring import Fit, Template

MODES = ("z", "t", "s")


@dataclass(frozen=True)
class Normalised:
    """A template whose scores are Z-, T- or S-normalised."""

    inner: Template
    mode: str
    z_mean: float
    z_sd: float
    cohort: Sequence[Template]

    def score(self, attempts: np.ndarray) -> np.ndarray:
        """Return the normalised score of each attempt."""
        raw = self.inner.score(attempts)
        z = (raw - self.z_mean) / self.z_sd
        if self.mode == "z":
            return z
        against = np.stack([template.score(attempts) for template in self.cohort])
        t = (raw - against.mean(axis=0)) / against.std(axis=0)
        return t if self.mode == "t" else (z + t) / 2


def normalised_fit(
    fit: Fit,
    mode: str,
    cohort_attempts: np.ndarray,
    cohort_templates: Mapping[int, Sequence[Template]],
) -> Fit:
    """Wrap ``fit`` so its templates return ``mode``-normalised scores.

    Raises:
        ValueError: ``mode`` is unknown; at fit time, no cohort templates for the enrolment size.

    """
    if mode not in MODES:
        raise ValueError(f"Unknown normalisation mode {mode!r}; expected one of {MODES}.")

    def fit_normalised(enrolment: np.ndarray) -> Normalised:
        inner = fit(enrolment)
        on_cohort = inner.score(cohort_attempts)
        cohort: Sequence[Template] = ()
        if mode != "z":
            if len(enrolment) not in cohort_templates:
                raise ValueError(f"No cohort templates for enrolment size {len(enrolment)}.")
            cohort = cohort_templates[len(enrolment)]
        return Normalised(inner, mode, float(on_cohort.mean()), float(on_cohort.std()), cohort)

    return fit_normalised
