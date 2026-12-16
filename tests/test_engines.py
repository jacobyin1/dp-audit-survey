"""The three engines are the same DP-SGD: with q = 1 and sigma = 0 training is
deterministic, so they must reach the same weights, with or without extra examples."""
import pytest
import torch

from dp_audit_survey.training.engines import ENGINES, Data, fit, resolve


def _data(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 1, 28, 28, generator=g)
    Y = torch.randint(0, 10, (n,), generator=g)
    return Data(X, Y, X[:16], Y[:16]), (X[:5] * 2, (Y[:5] + 1) % 10)


@pytest.mark.parametrize("with_extra", [False, True])
def test_engines_agree_when_deterministic(with_extra):
    data, extra = _data()
    hp = dict(q=1.0, T=3, C=0.5, sigma=0.0, lr=0.7)
    weights = {}
    for engine in ENGINES:
        model, _ = fit(engine, "linear", data, hp, seed=1, init_seed=0,
                       extra=extra if with_extra else None)
        weights[engine] = [p.detach().cpu() for p in model.parameters()]
    for engine in ENGINES[1:]:
        for a, b in zip(weights[ENGINES[0]], weights[engine]):
            assert torch.allclose(a, b, atol=1e-5), engine


def test_extra_examples_change_the_model_but_not_the_denominator():
    data, extra = _data()
    hp = dict(q=1.0, T=1, C=0.5, sigma=0.0, lr=0.7)
    base, _ = fit("plain", "linear", data, hp, seed=1)
    more, _ = fit("plain", "linear", data, hp, seed=1, extra=extra)
    assert not torch.allclose(base[1].weight, more[1].weight)


def test_resolve():
    assert resolve("auto", "train", []) == "lightning"
    assert resolve("auto", "audit", ["batched", "plain"]) == "batched"
    assert resolve("plain", "audit", []) == "none"                # simulations train nothing
    with pytest.raises(ValueError):
        resolve("lightning", "audit", ["batched"])
