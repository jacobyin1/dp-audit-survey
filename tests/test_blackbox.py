"""The batched linear trainer must be the same algorithm as dp_sgd_step + SGD."""

import numpy as np
import torch

from dp_audit_survey.audits.audit_sample import make_canaries, one_run_sample, phi_score
from dp_audit_survey.training.batched import linear_dp_grads, train_linear_runs
from dp_audit_survey.training.dp_sgd import clip_and_sum, dp_sgd_step, linear_model, per_example_grads


def _data(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_batched_grads_match_vmap_with_padding():
    x, y = _data(12)
    torch.manual_seed(0); m = linear_model()
    W, b = m[1].weight.detach(), m[1].bias.detach()
    ref = clip_and_sum(per_example_grads(m, x[:7], y[:7]), C=0.5)
    # run 0 sees the first 7 examples plus 5 padding rows; run 1 sees all 12
    valid = torch.ones(2, 12); valid[0, 7:] = 0
    gW, gb = linear_dp_grads(W.expand(2, -1, -1), b.expand(2, -1),
                             x.flatten(1).expand(2, -1, -1), y.expand(2, -1), valid, C=0.5)
    assert torch.allclose(gW[0], ref["1.weight"], atol=1e-5)
    assert torch.allclose(gb[0], ref["1.bias"], atol=1e-5)
    full = clip_and_sum(per_example_grads(m, x, y), C=0.5)
    assert torch.allclose(gW[1], full["1.weight"], atol=1e-5)


def _one_step_reference(m, xs, ys, lr, C, denom):
    ref = linear_model(); ref.load_state_dict(m.state_dict())
    opt = torch.optim.SGD(ref.parameters(), lr=lr)
    dp_sgd_step(ref, xs, ys, C=C, sigma=0.0, denom=denom)
    opt.step()
    return ref[1].weight, ref[1].bias


def test_one_step_matches_dp_sgd_step_and_canaries_only_where_included():
    """q = 1 and sigma = 0: every example is used, so the update is deterministic.
    Three canaries; run r must train on D plus exactly the canaries with include[r]."""
    x, y = _data(20)
    cx, cy = x[:3] * 3, (y[:3] + 1) % 10
    torch.manual_seed(0); m = linear_model()
    W0, b0 = m[1].weight.detach().clone(), m[1].bias.detach().clone()
    lr, C = 0.7, 0.5
    include = torch.tensor([[True, True, True], [False, False, False], [True, False, True]])
    W, b = train_linear_runs(x, y, include, cx, cy, q=1.0, T=1, C=C,
                             sigma=0.0, lr=lr, W0=W0, b0=b0, generator=torch.Generator())
    for r in range(3):
        k = include[r]
        rw, rb = _one_step_reference(m, torch.cat([x, cx[k]]), torch.cat([y, cy[k]]),
                                     lr, C, denom=len(x))             # denom = q * |D| in every run
        assert torch.allclose(W[r], rw, atol=1e-6), r
        assert torch.allclose(b[r], rb, atol=1e-6), r


def test_noise_scale_on_empty_batches():
    """q tiny: batches are (almost surely) empty, so q N (W - W0) / lr is pure N(0, sigma^2 C^2)."""
    x, y = _data(400)
    q, C, sigma = 1e-9, 1.5, 2.0
    W, _ = train_linear_runs(x, y, torch.zeros(16, 1, dtype=torch.bool), x[:1], y[:1], q=q, T=1,
                             C=C, sigma=sigma, lr=1.0, W0=torch.zeros(10, 784), b0=torch.zeros(10),
                             generator=torch.Generator().manual_seed(0))
    assert abs((W * q * 400).std().item() - sigma * C) < 0.05


def test_phi_score():
    W, b = torch.randn(3, 10, 784), torch.randn(3, 10)
    x, y = torch.randn(5, 784), torch.tensor([4, 0, 9, 4, 2])
    z = torch.einsum("rkd,md->rmk", W, x) + b[:, None]
    p = torch.softmax(z, -1).gather(-1, y.view(1, 5, 1).expand(3, 5, 1)).squeeze(-1).double()
    assert torch.allclose(phi_score(W, b, x, y).double(), torch.log(p / (1 - p)), atol=1e-4)


def test_pc_canaries_are_orthogonal_and_one_run_shapes():
    x, y = _data(300)
    cx, cy = make_canaries("pc", x, x, y, m=20)
    v = cx.flatten(1)
    G = v @ v.T / v.norm(dim=1).pow(2).mean()
    assert torch.allclose(G, torch.eye(20), atol=1e-4)                     # orthogonal, same norm
    assert cy.tolist() == [i % 10 for i in range(20)]
    S, scores, raw, ref = one_run_sample(x, y, cx, cy, q=0.1, T=3, C=1.0, sigma=1.0, lr=0.5,
                                           ref_runs=4)
    assert S.shape == scores.shape == raw.shape == (20,) and ref.shape == (4, 20)
    assert set(S.tolist()) <= {-1, 1}
    assert np.allclose(scores, raw - ref.mean(0))
