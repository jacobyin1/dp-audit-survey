"""The `batched` engine: DP-SGD for the linear model, many independent runs at once.

The linear model's per-example gradient has a closed form, so one batched matmul per
step trains R runs together, each with its own Poisson batches, noise and (optionally)
its own subset of m extra examples (canaries). Same algorithm as dp_sgd_step + SGD
(tests/test_blackbox.py, tests/test_engines.py).

Gradient canaries (GradientCanaries) are added to the sum of clipped gradients before
the noise, like dp_sgd_step's canary= hook: canary i is a Dirac gradient of norm C (its
clipped size) at one coordinate, sampled with probability q each step when included.
"""
from dataclasses import dataclass

import torch


@dataclass
class GradientCanaries:
    """m Dirac gradient canaries of norm C.
    include (R, m) bool: which runs include canary i.
    coords  (m, 2) long: (class, pixel) of the weight in W that canary i pushes, all distinct;
            None = DEDICATED coordinates: m extra parameters that no example's gradient
            touches and the model's output never uses (they get DP noise like every other
            parameter). Their dynamics are exactly linear, so this audits the noise and
            sampling, not the model."""
    include: torch.Tensor
    coords: torch.Tensor | None = None


def linear_dp_grads(W, b, x, y, valid, C):
    """Sum of clipped per-example gradients for R linear models at once.
    W (R, k, d), b (R, k), x (R, B, d), y (R, B), valid (R, B) in {0, 1} (padding).
    Per-example gradient of cross-entropy: dW = e x^T, db = e with e = softmax(z) - onehot(y),
    so its norm is |e| * sqrt(|x|^2 + 1)."""
    z = torch.baddbmm(b.unsqueeze(1), x, W.transpose(1, 2))              # (R, B, k)
    e = torch.softmax(z, -1) - torch.nn.functional.one_hot(y, W.shape[1]).to(z.dtype)
    norm = e.norm(dim=-1) * (x.pow(2).sum(-1) + 1).sqrt()
    c = (C / (norm + 1e-12)).clamp(max=1.0) * valid                       # same rule as clip_and_sum
    ec = e * c.unsqueeze(-1)
    return torch.bmm(ec.transpose(1, 2), x), ec.sum(1)                   # (R, k, d), (R, k)


def train_linear_runs(X, Y, include, canary_x, canary_y, *, q, T, C, sigma, lr,
                      W0, b0, generator, grad=None, step_hook=None):
    """R independent DP-SGD runs of the linear model with m candidate canaries.
    include (R, m) bool: run r trains on D plus the canaries j with include[r, j].
    Each step, every example (and each included canary) is sampled independently with
    probability q; the update is
    W -= lr * (sum of clipped grads + N(0, sigma^2 C^2)) / (q * N), with N = |D| in every run.
    Returns the final W (R, k, d) and b (R, k); with grad (GradientCanaries) also the final
    value of every gradient canary's coordinate, (R, m_grad). Without grad the random
    numbers drawn are exactly those of earlier versions (results reproduce).
    step_hook(t, W, b, gW, gb, gG), if given, is called every step after the noise and
    before the update: W, b are the weights the step's gradients were computed at; gW, gb
    the privatized SUMS (what a white-box attacker reads from consecutive models, times
    q N / lr); gG (R, m_grad) the noisy sums on dedicated canary coordinates, else None.
    Do not modify them. It draws no random numbers, so results do not change."""
    dev, N, m = X.device, X.shape[0], canary_x.shape[0]
    Xa = torch.cat([X.flatten(1), canary_x.reshape(m, X[0].numel())])    # canaries are rows N..N+m-1
    Ya = torch.cat([Y, canary_y.reshape(m)])
    R = include.shape[0]
    W, b = W0.expand(R, -1, -1).clone(), b0.expand(R, -1).clone()
    denom = q * N
    if grad is not None:
        mg = grad.include.shape[1]
        if grad.coords is None:
            G = torch.zeros(R, mg, device=dev)                             # dedicated parameters, start at 0
        else:
            k, j = grad.coords[:, 0], grad.coords[:, 1]
            if len(set(zip(k.tolist(), j.tolist()))) < mg:
                raise ValueError("gradient canary coordinates must be distinct")
    for t in range(T):
        mask = torch.rand(R, N + m, generator=generator, device=dev) < q
        mask[:, N:] &= include
        counts = mask.sum(1)
        rows, cols = mask.nonzero(as_tuple=True)                           # row-major order
        pos = torch.arange(rows.numel(), device=dev) - (torch.cumsum(counts, 0) - counts)[rows]
        Bmax = max(int(counts.max()), 1)
        idx = torch.zeros(R, Bmax, dtype=torch.long, device=dev)
        valid = torch.zeros(R, Bmax, device=dev)
        idx[rows, pos], valid[rows, pos] = cols, 1.0
        gW, gb = linear_dp_grads(W, b, Xa[idx], Ya[idx], valid, C)
        if grad is not None:
            hit = (torch.rand(R, mg, generator=generator, device=dev) < q) & grad.include
            if grad.coords is not None:
                gW[:, k, j] += C * hit                                     # before the noise
        gW += torch.randn(gW.shape, generator=generator, device=dev) * (sigma * C)
        gb += torch.randn(gb.shape, generator=generator, device=dev) * (sigma * C)
        gG = None
        if grad is not None and grad.coords is None:                       # canary + its own noise
            gG = C * hit + torch.randn(R, mg, generator=generator, device=dev) * (sigma * C)
        if step_hook is not None:                                          # white-box view of step t
            step_hook(t, W, b, gW, gb, gG)
        W -= lr * gW / denom
        b -= lr * gb / denom
        if gG is not None:
            G -= lr * gG / denom
    if grad is None:
        return W, b
    return W, b, (G if grad.coords is None else W[:, k, j])
