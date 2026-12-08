"""Pre-training on external windows and carrying the weights into fine-tuning (decision 011).

Pre-training never sees CMU: it runs once per arm × seed and all 10 folds fine-tune from it
(decision 007). ``pretrain_mixed`` pre-trains on several sources (arm A3: Aalto + CA-159,
decision 012), one source per batch, drawn in proportion to its windows, each with its own P and
K. Settings are fixed, not tuned: learning rate 0.001, Adam, K = 4, P = 32 (decision 009; CA-159
K = 3, P = 42), training-time masking on. Only the encoder's weights carry over; the loss head
and the optimiser restart in every fine-tune, as in A0.
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch

from keystroke.models.gru import GRUEncoder
from keystroke.models.sampler import ConcatMixer, PKSampler
from keystroke.models.tensors import TimingScaler, encoder_arrays
from keystroke.models.train import Encoder, EncoderFactory, TrainConfig, train_encoder
from keystroke.models.windows import Windows, concat_windows

PRETRAIN_LR = 1e-3
PRETRAIN_K = 4
PRETRAIN_P = 128 // PRETRAIN_K


def pretrain(
    windows: Windows,
    scaler: TimingScaler,
    steps: int,
    seed: int,
    p: int = PRETRAIN_P,
    k: int = PRETRAIN_K,
    lr: float = PRETRAIN_LR,
    on_step: Callable[[int, Encoder], None] | None = None,
) -> tuple[GRUEncoder, list[float]]:
    """Pre-train a fresh ``GRUEncoder(seed)`` on ``windows``; return it and its losses."""
    config = TrainConfig(steps=steps, lr=lr, p=p, k=k, seed=seed)
    encoder = GRUEncoder(seed)
    sampler = PKSampler(windows.subject, windows.unit, p, k, seed)
    losses = train_encoder(encoder, encoder_arrays(windows, scaler), sampler, config, on_step)
    return encoder, losses


def pretrain_mixed(
    sources: Sequence[tuple[str, Windows, int, int]],
    scaler: TimingScaler,
    steps: int,
    seed: int,
    lr: float = PRETRAIN_LR,
    on_step: Callable[[int, Encoder], None] | None = None,
    on_batch: Callable[[str], None] | None = None,
) -> tuple[GRUEncoder, list[float]]:
    """Pre-train a fresh ``GRUEncoder(seed)`` on ``(name, windows, p, k)`` sources.

    Each batch comes from one source, chosen with probability proportional to its window count.
    The samplers and the mixer get independent streams derived from ``seed``. ``on_batch``, if
    given, receives the name of each batch's source (for checks).
    """
    streams = np.random.SeedSequence(seed).generate_state(len(sources) + 1)
    mixer = ConcatMixer(
        [
            (name, PKSampler(w.subject, w.unit, p, k, int(s)), len(w))
            for (name, w, p, k), s in zip(sources, streams[1:], strict=True)
        ],
        seed=int(streams[0]),
        on_batch=on_batch,
    )
    # The loss reads P and K from the mixer per batch; the config's p and k are the first source's.
    config = TrainConfig(steps=steps, lr=lr, p=mixer.p, k=mixer.k, seed=seed)
    encoder = GRUEncoder(seed)
    arrays = encoder_arrays(concat_windows([w for _, w, _, _ in sources]), scaler)
    losses = train_encoder(encoder, arrays, mixer, config, on_step)
    return encoder, losses


def from_pretrained(state: dict[str, torch.Tensor]) -> EncoderFactory:
    """Return a factory whose encoders all start from a private copy of ``state``."""
    frozen = {name: tensor.detach().clone() for name, tensor in state.items()}

    def make(seed: int) -> GRUEncoder:
        encoder = GRUEncoder(seed)
        encoder.load_state_dict(frozen)
        return encoder

    return make
