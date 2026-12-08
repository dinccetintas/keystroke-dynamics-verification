"""Which attempts build a subject's template and which attempts test it (brief, Part 4).

For a claimed subject inside a group of subjects (the 17 evaluation subjects, or one
17-subject validation half in development cross-validation):

| Set | Rows | Label |
| --- | --- | --- |
| Template, k = 200 | Own sessions 1-4, reps 1-50 | - |
| Template, k = 10 | Own session 1, reps 1-10 | - |
| Genuine test | Own sessions 5-8, reps 1-50 (200 rows) | 1 |
| Impostor test | Every other group member, sessions 5-8, reps 1-10 (40 each) | 0 |

Templates come from the past (sessions 1-4) and tests from the future (5-8), so a
template never contains a test row. The test set does not depend on ``enroll_k``.
Impostors come only from the group: in cross-validation the training half is in the
same table but must never act as an impostor.
"""

from collections.abc import Collection

import pandas as pd

ENROLL_KS = (10, 200)
TEST_SESSIONS = (5, 6, 7, 8)
IMPOSTOR_REPS = range(1, 11)


def enrolment_rows(table: pd.DataFrame, subject: str, enroll_k: int) -> pd.DataFrame:
    """Return the ``enroll_k`` attempts that build ``subject``'s template.

    Raises:
        ValueError: ``enroll_k`` is not one of the brief's two sizes, 10 or 200.

    """
    own = table[table["subject"] == subject]
    if enroll_k == 200:
        rows = own[own["sessionIndex"].between(1, 4)]
    elif enroll_k == 10:
        rows = own[(own["sessionIndex"] == 1) & own["rep"].between(1, 10)]
    else:
        raise ValueError(f"enroll_k must be one of {ENROLL_KS}, got {enroll_k}.")
    return rows.reset_index(drop=True)


def test_rows(table: pd.DataFrame, subject: str, group: Collection[str]) -> pd.DataFrame:
    """Return the attempts that test ``subject``'s template, with a ``label`` column.

    The attempt owner's ID is renamed from ``subject`` to ``attempt_subject``, the brief's
    name in ``scores.csv``: for impostors the claimed identity (``subject`` argument) and the
    person who typed differ, and one name for both invites scoring against the wrong template.

    Raises:
        ValueError: ``subject`` is not a member of ``group``.

    """
    if subject not in group:
        raise ValueError(f"{subject} is not in the group whose members act as impostors.")
    in_test_sessions = table["sessionIndex"].isin(TEST_SESSIONS)
    genuine = table[in_test_sessions & (table["subject"] == subject)]
    impostor = table[
        in_test_sessions
        & table["subject"].isin(group)
        & (table["subject"] != subject)
        & table["rep"].isin(IMPOSTOR_REPS)
    ]
    rows = pd.concat([genuine.assign(label=1), impostor.assign(label=0)], ignore_index=True)
    return rows.rename(columns={"subject": "attempt_subject"})
