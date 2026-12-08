"""The GRU encoder of decisions 008 (item 8) and 010 (pooling C)."""

import numpy as np
import torch

from keystroke.models.gru import EPS, GRUEncoder, mean_std_pool
from keystroke.models.tensors import N_FEATURES
from keystroke.models.windows import KEY_VOCAB, WINDOW


def _batch(n: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    features = torch.from_numpy(rng.normal(size=(n, WINDOW, N_FEATURES)).astype(np.float32))
    key = torch.from_numpy(rng.integers(0, len(KEY_VOCAB), size=(n, WINDOW)))
    return features, key


def test_pooling_is_mean_and_floored_standard_deviation_over_time():
    x = torch.tensor([[[1.0, 0.0], [3.0, 0.0]]])  # one window, 2 positions, 2 channels
    pooled = mean_std_pool(x)
    expected = [2.0, 0.0, (1.0 + EPS) ** 0.5, EPS**0.5]
    np.testing.assert_allclose(pooled.numpy()[0], expected, rtol=1e-6)


def test_pooling_gradient_is_finite_when_positions_are_equal():
    x = torch.ones(1, WINDOW, 3, requires_grad=True)
    mean_std_pool(x).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_encoder_maps_windows_to_d_dimensions():
    out = GRUEncoder(seed=0)(*_batch())
    assert out.shape == (6, 64)


def test_same_seed_same_weights_different_seed_different():
    a, b, c = GRUEncoder(seed=1), GRUEncoder(seed=1), GRUEncoder(seed=2)
    batch = _batch()
    torch.testing.assert_close(a(*batch), b(*batch))
    assert not torch.allclose(a(*batch), c(*batch))


def test_a_window_is_embedded_independently_of_its_batch():
    encoder = GRUEncoder(seed=0).eval()
    features, key = _batch(n=6)
    with torch.no_grad():
        alone = encoder(features[:1], key[:1])
        together = encoder(features, key)[:1]
    torch.testing.assert_close(alone, together)


def test_pooling_b_is_the_mean_over_time_only():
    encoder = GRUEncoder(seed=0, pooling="mean")
    assert encoder.project.in_features == 2 * 64
    features, key = _batch()
    outputs, _ = encoder.gru(torch.cat([features, encoder.key(key)], dim=-1))
    torch.testing.assert_close(encoder(features, key), encoder.project(outputs.mean(dim=1)))


def test_pooling_choice_leaves_the_default_unchanged():
    default, c = GRUEncoder(seed=3), GRUEncoder(seed=3, pooling="mean_std")
    batch = _batch()
    torch.testing.assert_close(default(*batch), c(*batch))


def test_pooling_b_shares_c_s_key_and_gru_initialisation():
    b, c = GRUEncoder(seed=5, pooling="mean"), GRUEncoder(seed=5)
    for name in ("key", "gru"):
        for pb, pc in zip(
            getattr(b, name).parameters(), getattr(c, name).parameters(), strict=True
        ):
            torch.testing.assert_close(pb, pc)


def test_unknown_pooling_is_refused():
    import pytest

    with pytest.raises(ValueError, match="pooling"):
        GRUEncoder(seed=0, pooling="max")


def test_without_indicators_the_missing_channels_are_ignored():
    from keystroke.models.tensors import FLIGHT_MISSING, HOLD_MISSING

    encoder = GRUEncoder(seed=0, indicators=False).eval()
    assert encoder.gru.input_size == N_FEATURES - 2 + 8
    features, key = _batch()
    flipped = features.clone()
    flipped[:, :, [HOLD_MISSING, FLIGHT_MISSING]] = (
        1.0 - flipped[:, :, [HOLD_MISSING, FLIGHT_MISSING]]
    )
    with torch.no_grad():
        torch.testing.assert_close(encoder(features, key), encoder(flipped, key))


def test_indicators_are_on_by_default():
    assert GRUEncoder(seed=0).gru.input_size == N_FEATURES + 8
