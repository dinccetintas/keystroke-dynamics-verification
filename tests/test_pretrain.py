"""Pre-training and carrying weights into fine-tuning (decision 011)."""

import numpy as np
import torch

from keystroke.models.gru import GRUEncoder
from keystroke.models.pretrain import from_pretrained, pretrain, pretrain_mixed
from keystroke.models.tensors import TimingScaler, encoder_arrays
from keystroke.models.train import embed
from keystroke.models.windows import WINDOW, Windows


def _windows(n_users: int = 40, units: int = 5, per_unit: int = 2, seed: int = 0) -> Windows:
    """Users whose holds differ by a per-user offset, so identity is learnable."""
    rng = np.random.default_rng(seed)
    n = n_users * units * per_unit
    subject = np.repeat([f"u{i:02d}" for i in range(n_users)], units * per_unit)
    unit = np.tile(np.repeat([f"s{j}" for j in range(units)], per_unit), n_users)
    offset = np.repeat(rng.uniform(0.05, 0.3, n_users), units * per_unit)[:, None]
    return Windows(
        subject=subject,
        unit=unit,
        key=rng.integers(0, 26, size=(n, WINDOW)),
        shifted=np.zeros((n, WINDOW), dtype=bool),
        hold=offset + rng.normal(0, 0.01, size=(n, WINDOW)),
        flight=rng.uniform(0.05, 0.4, size=(n, WINDOW - 1)),
    )


def test_pretraining_is_seeded_lowers_the_loss_and_reports_every_step():
    w = _windows()
    scaler = TimingScaler.fit(w)
    seen = []
    enc_a, losses_a = pretrain(
        w, scaler, steps=60, seed=0, p=8, on_step=lambda s, e: seen.append(s)
    )
    enc_b, losses_b = pretrain(w, scaler, steps=60, seed=0, p=8)
    assert seen == list(range(1, 61))
    assert losses_a == losses_b
    assert np.mean(losses_a[-10:]) < np.mean(losses_a[:10])
    arrays = encoder_arrays(w, scaler)
    np.testing.assert_array_equal(embed(enc_a, arrays), embed(enc_b, arrays))


def test_from_pretrained_starts_every_fine_tune_from_the_same_weights():
    w = _windows()
    encoder, _ = pretrain(w, TimingScaler.fit(w), steps=5, seed=0, p=8)
    factory = from_pretrained(encoder.state_dict())
    a, b = factory(1), factory(2)
    for name, tensor in encoder.state_dict().items():
        torch.testing.assert_close(a.state_dict()[name], tensor)
        torch.testing.assert_close(b.state_dict()[name], tensor)
    a.project.weight.data.zero_()  # changing one copy leaves the stored weights alone
    torch.testing.assert_close(factory(3).project.weight, encoder.project.weight)
    assert isinstance(a, GRUEncoder)


def test_mixed_pretraining_uses_each_source_with_its_own_p_and_k_and_is_seeded():
    big, small = _windows(seed=0), _windows(n_users=12, units=3, seed=1)
    scaler = TimingScaler.fit(big)
    sources = [("big", big, 8, 4), ("small", small, 6, 3)]
    drawn = []
    enc_a, losses_a = pretrain_mixed(
        sources, scaler, steps=40, seed=0, on_batch=lambda source: drawn.append(source)
    )
    enc_b, losses_b = pretrain_mixed(sources, scaler, steps=40, seed=0)
    assert len(losses_a) == 40
    assert losses_a == losses_b
    assert set(drawn) == {"big", "small"}
    assert drawn.count("big") > drawn.count("small")  # 400 windows against 72
    arrays = encoder_arrays(big, scaler)
    np.testing.assert_array_equal(embed(enc_a, arrays), embed(enc_b, arrays))
