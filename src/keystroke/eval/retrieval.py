"""MAP@R, a scorer-free measure of how well an embedding groups each person's attempts.

Musgrave et al. (arXiv 2003.08505, §3.2, Eq. 3-4): for one query, R is the number of
references of the query's class; the R nearest references are retrieved, and
MAP@R = (1/R) sum_{i=1..R} P(i), where P(i) is the precision at i if the i-th retrieval is
correct and 0 otherwise. The paper does not say whether the query is among its own
references; here it is not (our choice), and the references are the other attempts of the same
validation half. Embeddings are L2-normalised first, as for every Phase 2 scorer, so the ranking
is by direction. The result is the mean over all queries.
"""

import numpy as np


def average_precision_at_r(correct: np.ndarray) -> float:
    """MAP@R of one query from the correctness of its R nearest references, nearest first."""
    hits = np.cumsum(correct)
    precision = hits / np.arange(1, len(correct) + 1)
    return float(np.sum(precision * correct) / len(correct))


def map_at_r(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Mean MAP@R over every row as a query against all other rows."""
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)  # the query is not its own reference
    values = []
    for i, label in enumerate(labels):
        r = int(np.sum(labels == label)) - 1
        nearest = np.argsort(-similarity[i], kind="stable")[:r]
        values.append(average_precision_at_r(labels[nearest] == label))
    return float(np.mean(values))
