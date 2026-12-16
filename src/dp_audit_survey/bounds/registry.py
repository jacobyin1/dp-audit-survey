"""Bounds by name, so a config can pick them (conf/bound/*.yaml).

Every bound takes the scores an audit produced, the claim being audited and an rng,
and returns an eps lower bound. Each bound is valid on its own at its level; when you
apply several to the same scores, do not report the max of them as one bound.
"""
from dataclasses import dataclass, asdict

import numpy as np

MULTI, ONE = "multi", "one"     # (s_in, s_out) from many runs | (S, scores) from one run


@dataclass
class Claim:
    """What the audited mechanism claims (for simulations: its true eps)."""
    eps: float
    delta: float
    q: float | None = None      # DP-SGD sampling rate, steps and noise multiplier:
    T: int | None = None        # needed by e2_pld, recorded for everything else
    sigma: float | None = None

    def asdict(self):
        return asdict(self)


def _e1(sc, claim, rng, alpha=0.05):
    from dp_audit_survey.bounds.multi_bound import e1_eps
    return e1_eps(sc["s_in"], sc["s_out"], claim.delta, alpha, rng=rng)


def _e2_gdp(sc, claim, rng, alpha=0.05):
    from dp_audit_survey.bounds.multi_bound import e2_eps
    return e2_eps(sc["s_in"], sc["s_out"], claim.delta, alpha, rng=rng)


def _e2_pld(sc, claim, rng, alpha=0.05):
    from dp_audit_survey.bounds.mf_bound import e2_curve_eps, dpsgd_family
    if claim.q is None or claim.T is None:
        raise ValueError("e2_pld needs a DP-SGD claim with q and T")
    return e2_curve_eps(dpsgd_family(claim.q, claim.T, claim.delta), sc["s_in"], sc["s_out"],
                        alpha, rng=rng)


def _e3(sc, claim, rng, beta=0.05):
    from dp_audit_survey.bounds.one_bound import e3_eps_split
    return e3_eps_split(sc["S"], sc["scores"], claim.delta, beta, rng=rng)


def _e4(sc, claim, rng, family="eps_delta", r=0.25, confidence=0.95):
    from dp_audit_survey.bounds.e4 import e4_eps
    m = len(sc["S"])
    if isinstance(r, float):                              # a fraction of the canaries
        if not 0 < r <= 1:
            raise ValueError(f"e4: a fractional r must be in (0, 1], got {r}")
        r = max(1, round(r * m))                          # fixed before seeing the scores
    return e4_eps(sc["S"], sc["scores"], r, family=family, delta=claim.delta,
                  confidence=confidence)


BOUNDS = {"e1": (MULTI, _e1), "e2_gdp": (MULTI, _e2_gdp), "e2_pld": (MULTI, _e2_pld),
          "e3": (ONE, _e3), "e4": (ONE, _e4)}


def needs(fn):
    """Which kind of scores the bound function `fn` takes."""
    return BOUNDS[fn][0]


def compute(fn, params, scores, claim, rng):
    return float(BOUNDS[fn][1](scores, claim, rng, **params))
