"""The brief's fixed subject split into development and evaluation subjects.

Rule (brief, "Data"): sort subject IDs ascending as strings, number them from 0, and put
every position with ``position % 3 == 2`` in evaluation. On CMU this gives 17 evaluation
and 34 development subjects (decision 001, section 1). Every other module gets its
subject lists from here, so the rule exists in exactly one place.
"""

from collections.abc import Iterable


def split_subjects(ids: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return ``(development, evaluation)`` subject IDs, each in string-sorted order.

    Raises:
        ValueError: an ID appears more than once; that would shift every later position.

    """
    ordered = sorted(ids)
    if len(set(ordered)) != len(ordered):
        raise ValueError("Subject IDs must be unique.")
    development = [sid for position, sid in enumerate(ordered) if position % 3 != 2]
    evaluation = [sid for position, sid in enumerate(ordered) if position % 3 == 2]
    return development, evaluation
