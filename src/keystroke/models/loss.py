"""Angular prototypical loss (decision 009; Chung et al., arXiv 2003.11982, §2.2).

A batch holds P persons x K windows in person-major blocks (``PKSampler``). In each block the
last window is the query and the other K - 1 are the support; a person's prototype is the mean
of its support, so every prototype is built from the same number of windows. The logit between
a query and a prototype is ``w * cos + b`` with ``w > 0`` and ``b`` learned; the loss is the
cross-entropy of each query against all P prototypes, its own being the target.

The initial values (w = 10, b = -5) are our stated choice. The bias cancels in the softmax; it
is kept for parity with the published loss and costs nothing.
"""

import torch
import torch.nn.functional as F
from torch import nn

MIN_SCALE = 1e-6


class AngularPrototypical(nn.Module):
    """Cross-entropy over cosine similarities between queries and prototypes."""

    def __init__(self, init_w: float = 10.0, init_b: float = -5.0) -> None:
        """Create the learned scale ``w`` and bias ``b``."""
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(init_w)))
        self.b = nn.Parameter(torch.tensor(float(init_b)))

    def scale(self) -> torch.Tensor:
        """Return the scale actually used, kept positive."""
        return torch.clamp(self.w, min=MIN_SCALE)

    def forward(self, embeddings: torch.Tensor, p: int, k: int) -> torch.Tensor:
        """Return the mean loss over the P queries of a ``(P * K, d)`` batch.

        Raises:
            ValueError: the batch is not P x K, or K < 2.

        """
        if k < 2 or embeddings.shape[0] != p * k:
            raise ValueError(f"Need a (P * K, d) batch with K >= 2; got {tuple(embeddings.shape)}.")
        blocks = embeddings.view(p, k, -1)
        query = blocks[:, -1]
        prototype = blocks[:, :-1].mean(dim=1)
        cosine = F.cosine_similarity(query.unsqueeze(1), prototype.unsqueeze(0), dim=-1)
        logits = self.scale() * cosine + self.b
        return F.cross_entropy(logits, torch.arange(p, device=embeddings.device))
