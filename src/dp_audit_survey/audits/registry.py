"""Audits by name, so a config can pick them (conf/audit/*.yaml).

An audit turns a config into scores plus the claim they are tested against:
  kind "multi": scores = {"s_in", "s_out"}   (one score per training run, per world)
  kind "one"  : scores = {"S", "scores"}     (S[i] = +1 if canary i was in, else -1)
To add one: write a function (audit_cfg, ctx: Context) -> AuditOutput, add it to
AUDITS, and add conf/audit/<name>.yaml with `name`, `kind` and `engines` (the
training engines it supports, first = default; [] if it trains nothing).
"""
import time
from dataclasses import dataclass, field
from functools import cached_property, partial

import numpy as np

from dp_audit_survey.bounds.registry import Claim, MULTI, ONE


@dataclass
class AuditOutput:
    kind: str
    scores: dict
    claim: Claim
    label: str                      # one line describing the setting, for result tables
    info: dict = field(default_factory=dict)


@dataclass
class Context:
    """What every task needs besides its own config: the run's settings and the data."""
    train: object                   # cfg.train (eps, batch_size, epochs, C, lr, sampler)
    delta: float
    seed: int
    init_seed: int
    engine: str                     # resolved engine name (never "auto")
    engine_cfg: object
    model: str
    out_dir: str

    @cached_property
    def data(self):
        from dp_audit_survey.training.engines import Data
        return Data.fashion_mnist()

    @cached_property
    def dpsgd(self):
        """(hp, claim): q, T, sigma for the train config, and what the accountant claims."""
        from dp_audit_survey.accounting import dpsgd_schedule, epsilon
        t = self.train
        q, T, sigma = dpsgd_schedule(t.eps, self.delta, t.batch_size, self.data.n, t.epochs)
        claim = Claim(eps=epsilon(q, sigma, T, self.delta), delta=self.delta, q=q, T=T, sigma=sigma)
        return dict(q=q, T=T, C=t.C, sigma=sigma, lr=t.lr), claim

    def label(self):
        t = self.train
        s = f"{self.model}/{self.engine}, B={t.batch_size} ep={t.epochs} C={t.C:g} lr={t.lr:g}"
        return s + ("" if t.sampler == "poisson" else f", {t.sampler} sampling")


VIEW_LABEL = {"final": "", "steps": "white-box, "}


def blackbox(a, ctx, view="final"):
    """Sample canary, multi-run; view final (black-box) or steps (white-box)."""
    from dp_audit_survey.audits.audit_sample import make_canaries, multi_run_sample
    from dp_audit_survey.training.engines import device

    Xtr, Ytr, Xva, Yva = ctx.data.on(device())
    hp, claim = ctx.dpsgd
    cx, cy = make_canaries(a.canary, Xtr, Xva, Yva, 1, a.canary_index, a.canary_label)
    t0 = time.time()
    s_in, s_out = multi_run_sample(Xtr, Ytr, cx, cy, n_runs=a.runs, seed=ctx.seed, view=view,
                                   init_seed=ctx.init_seed, chunk=ctx.engine_cfg.chunk, **hp)
    return AuditOutput(
        kind=MULTI, scores=dict(s_in=s_in, s_out=s_out), claim=claim,
        label=f"{VIEW_LABEL[view]}{a.canary} canary, {a.runs}/world, {ctx.label()}",
        info=dict(N=ctx.data.n, canary_label=int(cy[0]), train_secs=round(time.time() - t0, 1),
                  separation=_separation_multi(s_in, s_out),
                  mean_in=float(s_in.mean()), mean_out=float(s_out.mean())))


def _one_run_any_engine(ctx, cx, cy, ref_runs):
    """One audited run plus reference runs, one model at a time, with any engine."""
    import torch
    from dp_audit_survey.audits.audit_sample import phi_from_logits
    from dp_audit_survey.training.engines import fit

    hp, _ = ctx.dpsgd
    m = len(cx)
    S = torch.where(torch.rand(m, generator=torch.Generator().manual_seed(ctx.seed)) < 0.5, 1, -1)
    phis = []
    for i in range(1 + ref_runs):                        # run 0 is audited; the rest see no canary
        extra = (cx[S == 1], cy[S == 1]) if i == 0 else None
        model, _ = fit(ctx.engine, ctx.model, ctx.data, hp, seed=ctx.seed * 1_000_003 + i,
                       init_seed=ctx.init_seed, extra=extra, sampler=ctx.train.sampler)
        with torch.no_grad():
            dev = next(model.parameters()).device
            phis.append(phi_from_logits(model(cx.to(dev)), cy.to(dev)).cpu().numpy())
    raw, ref = phis[0], np.array(phis[1:]).reshape(ref_runs, m)
    return S.numpy(), (raw - ref.mean(0) if ref_runs else raw), raw, ref


def blackbox_onerun(a, ctx, view="final"):
    """Sample canaries, one run; view final (black-box, any engine) or steps (white-box)."""
    from dp_audit_survey.audits.audit_sample import make_canaries, one_run_sample
    from dp_audit_survey.training.engines import device

    hp, claim = ctx.dpsgd
    t0 = time.time()
    if ctx.engine == "batched":                          # audited + reference runs in one batch
        Xtr, Ytr, Xva, Yva = ctx.data.on(device())
        cx, cy = make_canaries(a.canary, Xtr, Xva, Yva, a.m, a.canary_index, a.canary_label)
        S, scores, raw, ref = one_run_sample(Xtr, Ytr, cx, cy, seed=ctx.seed, init_seed=ctx.init_seed,
                                             ref_runs=a.ref_runs, view=view, **hp)
    elif view == "final":
        Xtr, _, Xva, Yva = ctx.data.cpu
        cx, cy = make_canaries(a.canary, Xtr, Xva, Yva, a.m, a.canary_index, a.canary_label)
        S, scores, raw, ref = _one_run_any_engine(ctx, cx, cy, a.ref_runs)
    else:
        raise ValueError(f"view {view!r} needs the batched engine")
    sep = lambda s: _separation(S, s)
    return AuditOutput(
        kind=ONE, scores=dict(S=S, scores=scores, raw=raw, ref=ref), claim=claim,
        label=f"{VIEW_LABEL[view]}{a.canary} canaries m={a.m}, ref={a.ref_runs}, {ctx.label()}",
        # separations use S: for reading results only, never feed them to a bound
        info=dict(N=ctx.data.n, n_in=int((S == 1).sum()), train_secs=round(time.time() - t0, 1),
                  separation=sep(scores), separation_raw=sep(raw)))


def _separation_multi(s_in, s_out):
    """(mean in - mean out) / pooled sd: for reading results only, never for a bound."""
    return float((s_in.mean() - s_out.mean()) / np.sqrt((s_in.var() + s_out.var()) / 2))


def _separation(S, s):
    """Separation of one-run scores. Uses S: for reading results only, never for a bound."""
    return _separation_multi(s[S == 1], s[S == -1])


def blackbox_gradient(a, ctx, view="final"):
    """Gradient canary, multi-run; view final (black-box) or steps (white-box)."""
    from dp_audit_survey.audits.audit_gradient import ideal_shift, multi_run_gradient
    from dp_audit_survey.training.engines import device

    Xtr, Ytr, _, _ = ctx.data.on(device())
    hp, claim = ctx.dpsgd
    t0 = time.time()
    s_in, s_out = multi_run_gradient(Xtr, Ytr, coord=a.coord, n_runs=a.runs, seed=ctx.seed, view=view,
                                     init_seed=ctx.init_seed, chunk=ctx.engine_cfg.chunk, **hp)
    info = dict(N=ctx.data.n, train_secs=round(time.time() - t0, 1),
                separation=_separation_multi(s_in, s_out),
                mean_in=float(s_in.mean()), mean_out=float(s_out.mean()))
    if view == "final":
        info["ideal_shift"] = ideal_shift(hp["q"], hp["T"], hp["sigma"])
    return AuditOutput(
        kind=MULTI, scores=dict(s_in=s_in, s_out=s_out), claim=claim,
        label=f"{VIEW_LABEL[view]}gradient canary ({a.coord}), {a.runs}/world, {ctx.label()}",
        info=info)


def blackbox_gradient_onerun(a, ctx, view="final"):
    """Gradient canaries, one run; view final (black-box) or steps (white-box)."""
    from dp_audit_survey.audits.audit_gradient import ideal_shift, one_run_gradient
    from dp_audit_survey.training.engines import device

    Xtr, Ytr, _, _ = ctx.data.on(device())
    hp, claim = ctx.dpsgd
    refs = a.ref_runs if a.ref_runs is not None else (0 if a.coord == "dedicated" else 16)
    t0 = time.time()
    S, scores, raw, ref = one_run_gradient(Xtr, Ytr, coord=a.coord, m=a.m, seed=ctx.seed, view=view,
                                           init_seed=ctx.init_seed, ref_runs=refs, **hp)
    info = dict(N=ctx.data.n, n_in=int((S == 1).sum()), train_secs=round(time.time() - t0, 1),
                separation=_separation(S, scores), separation_raw=_separation(S, raw))
    if view == "final":
        info["ideal_shift"] = ideal_shift(hp["q"], hp["T"], hp["sigma"])
    return AuditOutput(
        kind=ONE, scores=dict(S=S, scores=scores, raw=raw, ref=ref), claim=claim,
        label=f"{VIEW_LABEL[view]}gradient canaries ({a.coord}) m={a.m}, ref={refs}, {ctx.label()}",
        info=info)


def sim_gaussian(a, ctx):
    from dp_audit_survey.bounds.multi_bound import gdp_eps
    rng = np.random.default_rng(ctx.seed)
    if a.kind == MULTI:
        scores = dict(s_in=rng.normal(a.mu, 1, a.n), s_out=rng.normal(0, 1, a.n))
    else:
        S = rng.choice([-1, 1], a.n)
        scores = dict(S=S, scores=a.mu * (S == 1) + rng.normal(0, 1, a.n))
    # mu-GDP = one step of DP-SGD with q = 1 and sigma = 1/mu, so e2_pld applies too
    claim = Claim(eps=gdp_eps(a.mu, ctx.delta), delta=ctx.delta, q=1.0, T=1, sigma=1 / a.mu)
    return AuditOutput(a.kind, scores, claim, f"Gaussian mu={a.mu:g}, n={a.n}")


def sim_rr(a, ctx):
    rng = np.random.default_rng(ctx.seed)
    p = np.exp(a.eps) / (1 + np.exp(a.eps))
    if a.kind == MULTI:
        scores = dict(s_in=(rng.random(a.n) < p).astype(float),
                      s_out=(rng.random(a.n) > p).astype(float))
    else:
        S = rng.choice([-1, 1], a.n)
        scores = dict(S=S, scores=np.where(rng.random(a.n) < p, S, -S).astype(float))
    return AuditOutput(a.kind, scores, Claim(eps=a.eps, delta=ctx.delta),
                       f"randomized response eps={a.eps:g}, n={a.n}")


AUDITS = {"blackbox": blackbox, "blackbox_onerun": blackbox_onerun,
          "blackbox_gradient": blackbox_gradient, "blackbox_gradient_onerun": blackbox_gradient_onerun,
          # white-box: the same canaries, scored on every step's privatized gradient sum
          "whitebox": partial(blackbox, view="steps"),
          "whitebox_onerun": partial(blackbox_onerun, view="steps"),
          "whitebox_gradient": partial(blackbox_gradient, view="steps"),
          "whitebox_gradient_onerun": partial(blackbox_gradient_onerun, view="steps"),
          "sim_gaussian": sim_gaussian, "sim_rr": sim_rr}
