"""Train an encoder with the angular prototypical loss on P x K batches; embed windows.

The encoder is any ``nn.Module`` mapping ``(features (n, 10, 5) float, key (n, 10) long)`` to
``(n, d)``. A run is fixed by its ``TrainConfig``: the seed sets the encoder's initialisation
(done by the caller's factory), the batch order (the sampler) and the training-time masking.
Training uses Adam with a fixed learning rate and a fixed number of steps (decision 007's grid);
there is no early stopping, so no validation data is needed while training.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from keystroke.models.loss import AngularPrototypical
from keystroke.models.sampler import ConcatMixer, PKSampler
from keystroke.models.tensors import EncoderArrays, mask_timings

EMBED_BATCH = 4096

Encoder = nn.Module
EncoderFactory = Callable[[int], nn.Module]


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines one training run besides the data and the encoder's form."""

    steps: int
    lr: float
    p: int
    k: int
    seed: int
    mask: bool = True  # decision 008, item 5: training-time masking


def _tensors(features: np.ndarray, key: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(np.ascontiguousarray(features)), torch.from_numpy(key)


def train_encoder(
    encoder: Encoder,
    arrays: EncoderArrays,
    sampler: PKSampler | ConcatMixer,
    config: TrainConfig,
    on_step: Callable[[int, Encoder], None] | None = None,
) -> list[float]:
    """Train ``encoder`` in place for ``config.steps`` steps; return the loss of every step.

    The loss reads P and K from ``sampler`` after each draw, so a ``ConcatMixer`` whose sources
    have different batch shapes trains in the same loop. ``on_step(step, encoder)``, if given,
    runs after every step (1-based), for checkpoints such as the pre-training sanity gate;
    training mode is restored after it.
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    loss_fn = AngularPrototypical()
    optimiser = torch.optim.Adam([*encoder.parameters(), *loss_fn.parameters()], lr=config.lr)
    encoder.train()
    losses = []
    for _ in range(config.steps):
        index = sampler.batch()
        features = arrays.features[index]
        if config.mask:
            features = mask_timings(features, rng)
        embeddings = encoder(*_tensors(features, arrays.key[index]))
        loss = loss_fn(embeddings, p=sampler.p, k=sampler.k)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
        if on_step is not None:
            on_step(len(losses), encoder)
            encoder.train()
    return losses


def embed(encoder: Encoder, arrays: EncoderArrays) -> np.ndarray:
    """Return ``(n, d)`` embeddings in evaluation mode, without masking or gradients."""
    encoder.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(arrays.key), EMBED_BATCH):
            stop = start + EMBED_BATCH
            parts.append(encoder(*_tensors(arrays.features[start:stop], arrays.key[start:stop])))
    return torch.cat(parts).numpy().astype(np.float64)
