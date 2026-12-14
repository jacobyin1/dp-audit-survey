"""Multi-run audits with a held-out threshold.

E1: (eps, delta) lines            (Jagielski et al. 2020; Nasr et al. 2023, Eq. 9)
E2: mu-GDP / Gaussian curve       (Nasr et al. 2023, Eq. 12 and Corollary 5)
For E2 against the accountant's own curve, see mf_bound.py.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

from dp_audit_survey.audits.shared import error_rates, cp_upper, valid_cuts, _split, tau_at, rates_at


# ---------- E1 ----------
def _eps_from_rates(fpr, fnr, delta):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.fmax(np.log((1 - fpr - delta) / fnr), np.log((1 - fnr - delta) / fpr))


def best_tau(s_in, s_out, delta=1e-5, alpha=0.05):
    fp, fn, n = error_rates(s_in, s_out)
    e = _eps_from_rates(cp_upper(fp, n, alpha / 2), cp_upper(fn, n, alpha / 2), delta)
    e = np.where(valid_cuts(s_in, s_out), e, np.nan)
    return tau_at(s_in, s_out, int(np.nanargmax(e)))


def e1_eps(s_in, s_out, delta=1e-5, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng()
    (ai, ao), (bi, bo) = _split(s_in, s_out, rng)
    tau = best_tau(ai, ao, delta, alpha)                 # chosen on half A
    fpr, fnr = rates_at(bi, bo, tau, alpha)              # counted on half B
    return float(max(0.0, _eps_from_rates(fpr, fnr, delta)))


# ---------- E2 (Gaussian curve) ----------
def _mu_from_rates(fpr, fnr):
    """mu-GDP needs FNR >= Phi(Phi^-1(1-FPR) - mu)  =>  mu >= Phi^-1(1-FPR) - Phi^-1(FNR).
    norm.isf(p) = Phi^-1(1-p), accurate even when p is tiny."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return norm.isf(fpr) - norm.ppf(fnr)


def gdp_eps(mu, delta):
    """Smallest eps with delta(eps) <= delta for a mu-GDP mechanism (Nasr et al. Cor. 5)."""
    if mu <= 0:
        return 0.0
    f = lambda e: norm.cdf(-e / mu + mu / 2) - np.exp(e + norm.logcdf(-e / mu - mu / 2)) - delta
    if f(0) <= 0:
        return 0.0
    hi = 10.0
    while f(hi) > 0:                                     # widen until the root is bracketed
        hi *= 2
    return brentq(f, 0, hi)


def best_tau_mu(s_in, s_out, alpha=0.05):
    fp, fn, n = error_rates(s_in, s_out)
    mu = _mu_from_rates(cp_upper(fp, n, alpha / 2), cp_upper(fn, n, alpha / 2))
    mu = np.where(np.isfinite(mu) & valid_cuts(s_in, s_out), mu, -np.inf)
    return tau_at(s_in, s_out, int(np.argmax(mu)))


def e2_mu(s_in, s_out, alpha=0.05, rng=None):
    """Valid 1-alpha lower bound on mu, IF the mechanism is mu-GDP."""
    rng = rng or np.random.default_rng()
    (ai, ao), (bi, bo) = _split(s_in, s_out, rng)
    tau = best_tau_mu(ai, ao, alpha)
    fpr, fnr = rates_at(bi, bo, tau, alpha)
    return float(max(0.0, _mu_from_rates(fpr, fnr)))


def e2_eps(s_in, s_out, delta=1e-5, alpha=0.05, rng=None):
    return gdp_eps(e2_mu(s_in, s_out, alpha, rng), delta)
