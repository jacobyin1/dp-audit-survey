"""White-box audits: the per-step hook of the batched engine and the summed LLR scores."""
import math

import numpy as np
import pytest
import torch

from dp_audit_survey.audits.audit_gradient import multi_run_gradient, one_run_gradient
from dp_audit_survey.audits.audit_sample import multi_run_sample, one_run_sample
from dp_audit_survey.audits.runs import step_llr
from dp_audit_survey.training.batched import GradientCanaries, train_linear_runs


def _data(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_step_llr():
    o = torch.tensor([-1.0, 0.0, 2.0])
    assert torch.allclose(step_llr(o, 0.7, 1.0), 0.7 * o - 0.7 ** 2 / 2)           # q = 1: Gaussian
    want = torch.log(1 - 0.3 + 0.3 * torch.exp(0.7 * o - 0.245))
    assert torch.allclose(step_llr(o, 0.7, 0.3), want)
    assert torch.isfinite(step_llr(torch.tensor([1e4, -1e4]), 2.0, 0.5)).all()      # no overflow


@pytest.mark.parametrize("grad", [False, True])
def test_hook_sees_noisy_sums_and_changes_nothing(grad):
    """The hook gets the weights before the step and the privatized sums; the run is unchanged."""
    X, Y = _data()
    cx, cy = X[:2] * 0.5, Y[:2]
    R = 3
    inc = torch.tensor([[True, False], [False, True], [True, True]])
    hp = dict(q=0.4, T=5, C=1.0, sigma=0.8, lr=0.5, W0=torch.zeros(10, 784), b0=torch.zeros(10))
    gc = GradientCanaries(inc) if grad else None
    plain = train_linear_runs(X, Y, inc, cx, cy, generator=torch.Generator().manual_seed(3), grad=gc, **hp)
    seen = []
    hooked = train_linear_runs(X, Y, inc, cx, cy, generator=torch.Generator().manual_seed(3), grad=gc,
                               step_hook=lambda t, *a: seen.append([t] + [None if x is None else x.clone()
                                                                          for x in a]), **hp)
    for a, b in zip(plain, hooked):
        assert torch.equal(a, b)
    assert [s[0] for s in seen] == list(range(5))
    # replaying the observed sums reproduces the final weights: W_T = W_0 - lr / (q N) sum_t gW_t
    denom = 0.4 * len(X)
    W = torch.zeros(R, 10, 784) - 0.5 * sum(s[3] for s in seen) / denom
    assert torch.allclose(W, plain[0], atol=1e-5)
    assert torch.allclose(seen[2][1], torch.zeros(R, 10, 784) - 0.5 * (seen[0][3] + seen[1][3]) / denom,
                          atol=1e-5)
    if grad:
        G = -0.5 * sum(s[5] for s in seen) / denom
        assert torch.allclose(G, plain[2], atol=1e-6)
    else:
        assert seen[0][5] is None


def test_whitebox_gradient_dedicated_matches_theory():
    """q = 1: the transcript is T Gaussian observations, LLR ~ N(+-T mu^2 / 2, T mu^2), mu = 1/sigma."""
    X, Y = _data(64)
    s_in, s_out = multi_run_gradient(X, Y, coord="dedicated", n_runs=1500, chunk=1000, seed=1,
                                     view="steps", q=1.0, T=4, C=1.0, sigma=1.0, lr=0.3)
    assert abs(s_in.mean() - 2) < 0.15 and abs(s_out.mean() + 2) < 0.15
    assert abs(s_in.var() - 4) < 0.5 and abs(s_out.var() - 4) < 0.5


def test_whitebox_gradient_is_a_likelihood_ratio():
    """q < 1: exp(score) is the likelihood ratio, so its mean out of the world is 1."""
    X, Y = _data(64)
    s_in, s_out = multi_run_gradient(X, Y, coord="dedicated", n_runs=4000, chunk=2000, seed=2,
                                     view="steps", q=0.5, T=4, C=1.0, sigma=1.5, lr=0.3)
    assert abs(np.exp(s_out).mean() - 1) < 0.05
    assert s_in.mean() > 0 > s_out.mean()


@pytest.mark.parametrize("C, sigma", [(1.0, 1.0), (5.0, 0.2)])        # canary clipped / not clipped
def test_whitebox_sample_exact_when_data_is_constant(C, sigma):
    """All-zero images: the data's gradient sum in step 1 is a constant (bias only), so with
    q = 1, T = 1 the projected noisy sum is N(mu + c, 1) in and N(c, 1) out with
    mu = min(|g|, C) / (sigma C): the scores differ by mu^2 on average and have sd mu."""
    from dp_audit_survey.training.engines import new_model
    X, Y = torch.zeros(10, 1, 28, 28), torch.arange(10)
    cx = torch.zeros(1, 1, 28, 28)
    cx.view(-1)[7] = 1.0                                               # |x| = 1
    cy = torch.tensor([3])
    lin = new_model("linear", 0)[1]                                    # the audits' start (init_seed 0)
    with torch.no_grad():
        e = torch.softmax(lin(cx.view(1, -1))[0], 0) - torch.nn.functional.one_hot(cy, 10)[0]
    mu = min(float(e.norm()) * math.sqrt(2), C) / (sigma * C)          # |g| = |e| sqrt(|x|^2 + 1)
    s_in, s_out = multi_run_sample(X, Y, cx, cy, n_runs=3000, chunk=1000, seed=0, view="steps",
                                   q=1.0, T=1, C=C, sigma=sigma, lr=0.5, init_seed=0)
    assert abs((s_in.mean() - s_out.mean()) / mu ** 2 - 1) < 0.08
    assert abs(s_out.std() / mu - 1) < 0.05 and abs(s_in.std() / mu - 1) < 0.05


def test_whitebox_one_run_shapes():
    X, Y = _data(64)
    cx, cy = X[:6] * 0.3, Y[:6]
    S, scores, raw, ref = one_run_sample(X, Y, cx, cy, q=0.5, T=3, C=1.0, sigma=1.0, lr=0.3,
                                         ref_runs=2, view="steps")
    assert S.shape == scores.shape == raw.shape == (6,) and ref.shape == (2, 6)
    assert np.allclose(scores, raw - ref.mean(0))
    S, scores, raw, ref = one_run_gradient(X, Y, coord="real", m=12, ref_runs=0, view="steps",
                                           q=0.5, T=3, C=1.0, sigma=1.0, lr=0.3)
    assert scores.shape == (12,) and np.array_equal(scores, raw)
    with pytest.raises(ValueError):
        one_run_sample(X, Y, cx, cy, q=0.5, T=1, C=1.0, sigma=1.0, lr=0.3, view="bogus")
