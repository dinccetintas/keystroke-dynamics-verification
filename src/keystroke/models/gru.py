"""The sequence encoder (decision 008, item 8; pooling: decision 010, choice 1).

Per position the GRU reads the five input numbers of ``models.tensors`` (hold, flight, their
missing indicators, the shift bit) and an 8-dimensional learned embedding of the physical key.
A bidirectional GRU (2 layers × 64 units) gives 10 outputs of 128. Pooling C: their mean and
standard deviation over the 10 positions (256), then one linear layer to d = 64. Only the
window's own positions are pooled, so a window's embedding does not depend on its batch.
Pooling B (the mean only, then a linear layer from 128) is the arm of decision 010's C − B test.
``indicators=False`` drops the two missing-indicator channels (decision 008, item 5's
"without the indicator" arm; decision 017): missing timings are then plain zeros.
"""

import torch
from torch import nn

from keystroke.models.tensors import FLIGHT_MISSING, HOLD_MISSING, N_FEATURES
from keystroke.models.windows import KEY_VOCAB

KEY_DIM = 8
HIDDEN = 64
LAYERS = 2
EMBED_DIM = 64
EPS = 1e-5  # floor inside the square root: finite gradient when all positions are equal
POOLINGS = {"mean_std": 2, "mean": 1}  # pooling -> statistics per output channel (C, B)


def mean_std_pool(outputs: torch.Tensor) -> torch.Tensor:
    """Concatenate the mean and ``sqrt(var + EPS)`` over time of ``(n, T, c)`` outputs."""
    mean = outputs.mean(dim=1)
    var = outputs.var(dim=1, unbiased=False)
    return torch.cat([mean, torch.sqrt(var + EPS)], dim=-1)


class GRUEncoder(nn.Module):
    """Key embedding + bidirectional GRU + pooling over time + linear projection."""

    def __init__(self, seed: int, pooling: str = "mean_std", indicators: bool = True) -> None:
        """Initialise every weight from ``seed`` (PyTorch's default initialisers).

        ``pooling`` is ``"mean_std"`` (C, decision 010) or ``"mean"`` (B). Only the projection's
        input size depends on it, and it is created last, so for one seed B and C start from
        the same key embedding and GRU weights. ``indicators=False`` ignores the two
        missing-indicator input channels (the GRU then reads 3 + 8 numbers per position).

        Raises:
            ValueError: ``pooling`` is neither of the two.

        """
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"Unknown pooling {pooling!r}; expected one of {sorted(POOLINGS)}.")
        self.pooling = pooling
        self.channels = [
            c for c in range(N_FEATURES) if indicators or c not in (HOLD_MISSING, FLIGHT_MISSING)
        ]
        torch.manual_seed(seed)
        self.key = nn.Embedding(len(KEY_VOCAB), KEY_DIM)
        self.gru = nn.GRU(
            input_size=len(self.channels) + KEY_DIM,
            hidden_size=HIDDEN,
            num_layers=LAYERS,
            batch_first=True,
            bidirectional=True,
        )
        self.project = nn.Linear(POOLINGS[pooling] * 2 * HIDDEN, EMBED_DIM)

    def forward(self, features: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Embed ``(n, 10, 5)`` features and ``(n, 10)`` key indices into ``(n, 64)``."""
        features = features if len(self.channels) == N_FEATURES else features[..., self.channels]
        outputs, _ = self.gru(torch.cat([features, self.key(key)], dim=-1))
        pooled = mean_std_pool(outputs) if self.pooling == "mean_std" else outputs.mean(dim=1)
        return self.project(pooled)
