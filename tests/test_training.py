import math

import pytest
import torch
from torch import nn

from dp_audit_survey.accounting import calibrate_sigma, epsilon
from dp_audit_survey.training.dp_sgd import (clip_and_sum, dp_sgd_loop, dp_sgd_step, linear_model,
                                    per_example_grads, train_dpsgd, accuracy)
from dp_audit_survey.training.lightning import DPModule
from dp_audit_survey.training.sampling import poisson_batches, shuffled_batches, PoissonBatchSampler


def _data(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_vmap_step_matches_reference_loop():
    """With sigma=0 the vmap step and the per-example loop must give the same update."""
    x, y = _data(16)
    torch.manual_seed(0); a = linear_model()
    b = linear_model(); b.load_state_dict(a.state_dict())
    dp_sgd_step(a, x, y, C=0.5, sigma=0.0, denom=16)
    dp_sgd_loop(b, torch.optim.SGD(b.parameters(), lr=1.0), x, y, C=0.5, sigma=0.0, denom=16)
    for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6), n


def test_grad_shapes_and_noise_scale():
    x, y = _data(32)
    m = linear_model()
    noisy = dp_sgd_step(m, x, y, C=1.0, sigma=3.0, denom=32)
    for k, p in m.named_parameters():
        assert p.grad.shape == p.shape                       # the original bug: shape (B, ...)
    # with an empty batch the privatized sum is pure noise with std sigma*C
    noisy = dp_sgd_step(m, x[:0], y[:0], C=2.0, sigma=3.0, denom=32)
    assert abs(noisy["1.weight"].std().item() - 6.0) < 0.3


def test_clipping_bounds_each_example():
    x, y = _data(8)
    m = linear_model()
    grads = per_example_grads(m, x * 100, y)
    for i in range(8):
        one = clip_and_sum({k: g[i:i + 1] for k, g in grads.items()}, C=0.7)
        norm = math.sqrt(sum(v.pow(2).sum().item() for v in one.values()))
        assert norm <= 0.7 + 1e-5


def test_gradient_canary_is_added_before_noise():
    x, y = _data(4)
    m = linear_model()
    can = {k: torch.zeros_like(p) for k, p in m.named_parameters()}
    can["1.weight"][3, 5] = 1.0
    base = dp_sgd_step(m, x, y, C=1.0, sigma=0.0, denom=4)
    with_can = dp_sgd_step(m, x, y, C=1.0, sigma=0.0, denom=4, canary=can)
    assert torch.isclose(with_can["1.weight"][3, 5] - base["1.weight"][3, 5], torch.tensor(1.0))


def test_poisson_batch_sizes():
    g = torch.Generator().manual_seed(0)
    sizes = [len(b) for b in poisson_batches(10_000, 0.02, 500, g)]
    assert len(sizes) == 500
    assert abs(sum(sizes) / 500 - 200) < 3                   # mean q*N
    assert len(set(sizes)) > 10                              # sizes vary


def test_shuffled_batches_fixed_size_and_count():
    sizes = [len(b) for b in shuffled_batches(1000, 64, 40)]
    assert sizes == [64] * 40


def test_lightning_sampler_length():
    s = PoissonBatchSampler(5000, 0.01, steps=100, seed=1)
    batches = list(s)
    assert len(batches) == 100 and abs(sum(map(len, batches)) / 100 - 50) < 3


def test_accountant_and_calibration():
    q, T, d = 256 / 50_000, 1950, 1e-5
    sigma = calibrate_sigma(8.0, q, T, d)
    assert epsilon(q, sigma, T, d) <= 8.0
    assert epsilon(q, sigma - 0.01, T, d) > 8.0 - 0.05       # close to the smallest such sigma


def test_train_loop_learns_and_runs_exactly_T_steps():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2000, 1, 28, 28, generator=g)
    w = torch.randn(784, 10, generator=g)
    Y = (X.flatten(1) @ w).argmax(1)
    steps = []
    torch.manual_seed(0)
    m = train_dpsgd(linear_model(), X, Y, q=0.05, T=60, C=1.0, sigma=0.5, lr=2.0,
                    generator=g, eval_fn=lambda m, t: steps.append(t), eval_every=1)
    assert steps[-1] == 60
    assert accuracy(m, X, Y) > 0.3                           # chance is 0.1


def test_dpmodule_requires_q():
    with pytest.raises(ValueError):
        DPModule(lr=0.1, C=1.0, sigma=1.0)
