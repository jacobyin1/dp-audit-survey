"""Gradient-canary audits, black-box (final model) and white-box (every step).

The auditor controls the training code and adds a Dirac gradient of norm C (its
clipped size) at one coordinate, sampled with probability q each step like any
example. DP-SGD's analysis covers any contribution of norm <= C, so this audits the
algorithm.

view "steps" (WHITE-BOX: the attacker sees every intermediate model, hence every
privatized gradient sum): o_t = noisy_sum_t[coordinate] / (sigma C) is N(0, 1) out and
N(1/sigma, 1) with probability q in. Score = sum_t log(1 - q + q exp(mu o_t - mu^2/2)),
mu = 1/sigma (runs.step_llr): the likelihood ratio of the whole transcript, the optimal
test. On a dedicated coordinate this is exactly the mechanism the PLD accountant
analyses, so E2-PLD and E4-eps_delta should come close to the claimed eps: a unit test
of the implementation (noise scale, sampling rate, accounting), not an attack. E2-GDP
and E4-gaussian are approximate (subsampled DP-SGD is not exactly Gaussian).

view "final" (BLACK-BOX: the attacker sees only the FINAL weights).
Score: how far the canary's coordinate moved against the canary's push, in units of
the accumulated noise:  s = (theta_0 - theta_T) * q N / (lr * sigma * C * sqrt(T)).
Out of the world, s is N(0, 1) (dedicated coordinate); in it, the mean is shifted by
K / (sigma sqrt T), K ~ Bin(T, q): ideal shift q sqrt(T) / sigma (0.87 at eps 8, 0.43 at
eps 2 with the tuned settings). The final weight is a sum over steps, so this view is
more private than the transcript the accountant describes (exact eps of this view:
4.09 at claimed 8, 1.75 at claimed 2).

Coordinates (`coord`):
  dedicated : extra parameters nothing else touches. Exactly linear: canaries are
              independent and the scores follow the model above exactly.
  real      : weights W[class, pixel] of the linear model, pixels with the smallest mean
              square first (the data's gradients touch them least); the data adds drift
              and noise, so the audit is looser. One-run scores subtract each
              coordinate's mean over reference runs.

Black-box bounds: E1 and E3 are valid. E2-PLD is a valid but loose lower bound on DP-SGD's eps
(its curves describe the full transcript, not the final model). E2-GDP and E4-gaussian
assume a Gaussian mechanism, which this is not (a binomial mixture of Gaussians): their
eps numbers may be wrong. E4-eps_delta assumes independent canaries: exact for dedicated
coordinates, approximate for real ones.
"""
import math

import torch

from dp_audit_survey.audits.runs import multi_run, one_run, step_llr
from dp_audit_survey.training.batched import GradientCanaries, train_linear_runs
from dp_audit_survey.training.engines import new_model


def gradient_coords(coord, Xtr, m, n_classes=10):
    """None for dedicated coordinates; else (m, 2) distinct (class, pixel) weights of the
    linear model: pixels in order of increasing mean square, all classes of a pixel first."""
    if coord == "dedicated":
        return None
    if coord != "real":
        raise ValueError(f"coord must be dedicated or real, got {coord!r}")
    d = Xtr[0].numel()
    if m > n_classes * d:
        raise ValueError(f"at most {n_classes * d} real coordinates")
    quiet = Xtr.flatten(1).pow(2).mean(0).argsort()
    i = torch.arange(m, device=Xtr.device)
    return torch.stack([i % n_classes, quiet[i // n_classes]], 1)


def ideal_shift(q, T, sigma):
    """Expected score shift of an included canary on a dedicated coordinate: q sqrt(T) / sigma."""
    return q * math.sqrt(T) / sigma


VIEWS = ("final", "steps")


def _trainer(X, Y, coords, *, q, T, C, sigma, lr, init_seed, view="final"):
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    lin = new_model("linear", init_seed)[1]
    W0, b0 = lin.weight.detach().to(X.device), lin.bias.detach().to(X.device)
    start = None if coords is None else W0[coords[:, 0], coords[:, 1]]
    scale = q * X.shape[0] / (lr * sigma * C * math.sqrt(T))
    no_samples = X[:0], Y[:0]

    def train_and_score(include, g):
        inc = include if include.dim() == 2 else include[:, None]        # (R, m)
        llr = torch.zeros(inc.shape, device=X.device)

        def hook(t, W, b, gW, gb, gG):                                    # white-box: read every step
            o = (gG if coords is None else gW[:, coords[:, 0], coords[:, 1]]) / (sigma * C)
            llr.add_(step_llr(o, 1 / sigma, q))

        _, _, final = train_linear_runs(
            X, Y, torch.zeros(inc.shape[0], 0, dtype=torch.bool, device=X.device), *no_samples,
            q=q, T=T, C=C, sigma=sigma, lr=lr, W0=W0, b0=b0, generator=g,
            grad=GradientCanaries(inc, coords), step_hook=hook if view == "steps" else None)
        if view == "steps":
            s = llr
        else:
            init = 0.0 if coords is None else start
            s = (init - final) * scale
        return s if include.dim() == 2 else s[:, 0]
    return train_and_score


def multi_run_gradient(X, Y, *, coord, n_runs, q, T, C, sigma, lr, seed=0, init_seed=0, chunk=128,
                       view="final"):
    """One gradient canary; n_runs per world. Returns (s_in, s_out)."""
    tas = _trainer(X, Y, gradient_coords(coord, X, 1), q=q, T=T, C=C, sigma=sigma, lr=lr,
                   init_seed=init_seed, view=view)
    return multi_run(tas, n_runs=n_runs, seed=seed, chunk=chunk, device=X.device)


def one_run_gradient(X, Y, *, coord, m, q, T, C, sigma, lr, seed=0, init_seed=0, ref_runs=16,
                     view="final"):
    """m gradient canaries, each in with probability 1/2, one audited run (+ references).
    Returns S, scores, raw, ref as one_run does."""
    tas = _trainer(X, Y, gradient_coords(coord, X, m), q=q, T=T, C=C, sigma=sigma, lr=lr,
                   init_seed=init_seed, view=view)
    return one_run(tas, m=m, seed=seed, ref_runs=ref_runs, device=X.device)
