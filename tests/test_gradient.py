"""Gradient canaries in the batched engine, and the black-box gradient audits."""
import math

import numpy as np
import pytest
import torch

from dp_audit_survey.audits.audit_gradient import (gradient_coords, ideal_shift, multi_run_gradient,
                                                   one_run_gradient)
from dp_audit_survey.training.batched import GradientCanaries, train_linear_runs


def _data(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)


def _train(X, Y, include, coords, **kw):
    hp = dict(q=1.0, T=1, C=0.5, sigma=0.0, lr=0.7, W0=torch.zeros(10, 784), b0=torch.zeros(10),
              generator=torch.Generator().manual_seed(0)) | kw
    none = torch.zeros(include.shape[0], 0, dtype=torch.bool)
    return train_linear_runs(X, Y, none, X[:0], Y[:0], grad=GradientCanaries(include, coords), **hp)


@pytest.mark.parametrize("coords", [None, torch.tensor([[0, 5], [3, 100]])])
def test_canary_push_is_exact_when_deterministic(coords):
    """q = 1, sigma = 0: an included canary moves its coordinate by -lr C / (q N), others not at all."""
    X, Y = _data()
    include = torch.tensor([[True, False], [False, True], [False, False]])
    W, b, final = _train(X, Y, include, coords)
    W_ref, b_ref = train_linear_runs(X, Y, torch.zeros(3, 0, dtype=torch.bool), X[:0], Y[:0], q=1.0, T=1,
                                     C=0.5, sigma=0.0, lr=0.7, W0=torch.zeros(10, 784),
                                     b0=torch.zeros(10), generator=torch.Generator())
    push = -0.7 * 0.5 / len(X)
    start = 0.0 if coords is None else W_ref[:, coords[:, 0], coords[:, 1]]
    assert torch.allclose(final - start, push * include.float(), atol=1e-7)
    if coords is None:                                     # dedicated: the model is untouched
        assert torch.equal(W, W_ref) and torch.equal(b, b_ref)
    else:                                                  # real: only the canary weights moved
        moved = (W - W_ref).abs() > 0
        assert moved.sum() == include.sum()


def test_dedicated_scores_match_theory():
    """Out: N(0, 1). In: mean shift q sqrt(T) / sigma (K ~ Bin(T, q) inclusions)."""
    X, Y = _data(64)
    hp = dict(q=0.5, T=16, C=1.0, sigma=1.0, lr=0.3)
    s_in, s_out = multi_run_gradient(X, Y, coord="dedicated", n_runs=1500, chunk=1000, seed=1, **hp)
    assert abs(s_out.mean()) < 0.1 and abs(s_out.std() - 1) < 0.06
    assert abs(s_in.mean() - ideal_shift(0.5, 16, 1.0)) < 0.1             # = 2
    # variance of the in world: 1 + Var(K) / (sigma^2 T) = 1 + T q (1 - q) / T
    assert abs(s_in.var() - (1 + 0.25)) < 0.15


def test_one_run_shapes_and_real_coords():
    X, Y = _data(64)
    c = gradient_coords("real", X, 25)
    assert c.shape == (25, 2) and len({tuple(r) for r in c.tolist()}) == 25
    assert c[:10, 1].unique().numel() == 1                                # one pixel, all 10 classes
    S, scores, raw, ref = one_run_gradient(X, Y, coord="real", m=25, ref_runs=3,
                                           q=0.5, T=4, C=1.0, sigma=1.0, lr=0.3)
    assert S.shape == scores.shape == (25,) and ref.shape == (3, 25)
    assert np.allclose(scores, raw - ref.mean(0))
    assert gradient_coords("dedicated", X, 25) is None
    with pytest.raises(ValueError):
        gradient_coords("bogus", X, 1)
