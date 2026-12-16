"""Drivers shared by the batched audits: how runs are split into worlds, seeded and scored.

multi_run: chunks of runs, half "in" (canary included) and half "out"; one score per run.
one_run:   m canaries with random bits S, one audited run plus reference runs that
           include no canary, trained together; scores calibrated by the references.

`train_and_score(include, generator)` trains one batch of runs on the device and returns
their scores; include is (R,) for multi_run and (R, m) for one_run. The seeding matches
earlier versions, so stored results reproduce.

step_llr: the white-box per-step likelihood ratio that white-box scores sum over steps.
"""
import math

import numpy as np
import torch


def multi_run(train_and_score, *, n_runs, seed, chunk, device):
    """Returns (s_in, s_out), n_runs scores per world."""
    if chunk < 2:
        raise ValueError("chunk must be >= 2 (half in, half out)")
    s_in, s_out = [], []
    done = 0
    while done < n_runs:
        r = min(chunk // 2, n_runs - done)
        g = torch.Generator(device=device).manual_seed(seed * 1_000_003 + done)
        include = torch.arange(2 * r, device=device) < r                  # first r in, last r out
        with torch.no_grad():
            s = train_and_score(include, g).cpu().numpy()
        s_in.append(s[:r]); s_out.append(s[r:])
        done += r
    return np.concatenate(s_in), np.concatenate(s_out)


def one_run(train_and_score, *, m, seed, ref_runs, device):
    """Returns S (m,) in {+1, -1}, scores (m,), raw (m,) and ref (ref_runs, m).
    scores = raw - mean over reference runs (raw if ref_runs == 0). The reference runs
    never see S, so the calibration does not leak it."""
    g = torch.Generator(device=device).manual_seed(seed)
    S = torch.where(torch.rand(m, generator=g, device=device) < 0.5, 1, -1)
    include = torch.zeros(1 + ref_runs, m, dtype=torch.bool, device=device)
    include[0] = S == 1                                                   # references: no canaries
    with torch.no_grad():
        s = train_and_score(include, g).cpu().numpy()                     # (1 + ref_runs, m)
    raw, ref = s[0], s[1:]
    return S.cpu().numpy(), (raw - ref.mean(0) if ref_runs else raw), raw, ref


def step_llr(o, mu, q):
    """White-box per-step log likelihood ratio of "canary in" vs "out".
    o: the step's noisy sum along the canary's direction in noise units (sigma C), which
    is N(0, 1) out and, in, N(mu, 1) with probability q (the canary was sampled), else
    N(0, 1). Returns log(1 - q + q exp(mu o - mu^2 / 2)), computed stably; summing it
    over the steps gives the optimal (Neyman-Pearson) test for the whole transcript."""
    log_miss = math.log1p(-q) if q < 1 else -math.inf
    return torch.logaddexp(torch.full_like(o, log_miss), math.log(q) + mu * o - mu * mu / 2)
