"""Tests for the angular prototypical loss (decision 009; Chung et al., arXiv 2003.11982, §2.2)."""

import math

import pytest
import torch

from keystroke.models.loss import AngularPrototypical


def test_known_value_when_each_query_matches_only_its_own_prototype():
    """P = 2, K = 2: cosine matrix is the identity, so loss = log(1 + exp(-w))."""
    emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])  # person-major, K = 2
    loss_fn = AngularPrototypical(init_w=2.0, init_b=-5.0)

    loss = loss_fn(emb, p=2, k=2)

    assert loss.item() == pytest.approx(math.log1p(math.exp(-2.0)), rel=1e-5)


def test_bias_cancels_in_the_softmax():
    emb = torch.randn(12, 8, generator=torch.Generator().manual_seed(0))

    a = AngularPrototypical(init_w=10.0, init_b=-5.0)(emb, p=4, k=3)
    b = AngularPrototypical(init_w=10.0, init_b=3.0)(emb, p=4, k=3)

    assert a.item() == pytest.approx(b.item(), rel=1e-6)


def test_last_window_of_each_block_is_the_query():
    """The prototype is the mean of the first K - 1 windows; moving the odd one out changes it."""
    own = [1.0, 0.0]
    other = [0.0, 1.0]
    as_query = torch.tensor([own, own, other, other, other, own])  # person 1's query looks like 0
    as_support = torch.tensor([other, own, own, own, other, other])  # same rows, odd one first
    loss_fn = AngularPrototypical()

    assert loss_fn(as_query, p=2, k=3) > loss_fn(as_support, p=2, k=3)


def test_scale_and_bias_are_learned_and_scale_stays_positive():
    loss_fn = AngularPrototypical(init_w=10.0, init_b=-5.0)
    emb = torch.randn(8, 4, requires_grad=True)

    loss_fn(emb, p=4, k=2).backward()

    assert loss_fn.w.grad is not None and emb.grad is not None
    with torch.no_grad():
        loss_fn.w.fill_(-3.0)
    assert torch.isfinite(loss_fn(emb, p=4, k=2))
    assert loss_fn.scale().item() > 0


def test_wrong_batch_shape_is_refused():
    loss_fn = AngularPrototypical()

    with pytest.raises(ValueError):
        loss_fn(torch.randn(7, 4), p=4, k=2)
    with pytest.raises(ValueError):
        loss_fn(torch.randn(4, 4), p=4, k=1)  # K = 1 leaves no support
