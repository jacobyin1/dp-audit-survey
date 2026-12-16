"""Sanity checks on mechanisms with a known true eps (rung 1 of the ladder).
A valid 95% lower bound should exceed the truth in at most ~5% of seeds."""
import numpy as np
import pytest

from dp_audit_survey.bounds.multi_bound import e1_eps, e2_eps, e2_mu, gdp_eps
from dp_audit_survey.bounds.mf_bound import gdp_family, e2_curve_eps, ClaimedCurve, violates
from dp_audit_survey.bounds.one_bound import (e3_eps, e3_eps_split, e3_eps_preset,
                                             guesses_from_scores)

DELTA = 1e-5
TRUE_GAUSS = gdp_eps(1.0, DELTA)            # 4.377


def gaussian_runs(n, mu, rng):
    return rng.normal(mu, 1, n), rng.normal(0, 1, n)


def rr_runs(n, eps, rng):
    p = np.exp(eps) / (1 + np.exp(eps))
    return (rng.random(n) < p).astype(float), (rng.random(n) > p).astype(float)


def gaussian_one_run(m, mu, rng):
    S = rng.choice([-1, 1], m)
    return S, mu * (S == 1) + rng.normal(0, 1, m)


def rr_one_run(m, eps, rng):
    S = rng.choice([-1, 1], m)
    keep = rng.random(m) < np.exp(eps) / (1 + np.exp(eps))
    return S, np.where(keep, S, -S).astype(float)


def _repeat(fn, seeds=20):
    return np.array([fn(np.random.default_rng(s), np.random.default_rng(1000 + s)) for s in range(seeds)])


def test_gdp_eps_known_value():
    assert abs(TRUE_GAUSS - 4.3772) < 1e-3
    assert gdp_eps(20.0, 1e-14) > 200                        # bracket widening works


def test_e1_e2_gaussian_valid_and_e2_tighter():
    r = _repeat(lambda g, h: [e1_eps(*gaussian_runs(10_000, 1.0, g), DELTA, rng=h),
                              e2_eps(*gaussian_runs(10_000, 1.0, g), DELTA, rng=h)])
    assert (r > TRUE_GAUSS).sum(0).max() <= 2                # <= 10% of 20 seeds
    assert r[:, 1].mean() > r[:, 0].mean() + 1


def test_e1_handles_ties_on_randomized_response():
    r = _repeat(lambda g, h: e1_eps(*rr_runs(10_000, 1.0, g), DELTA, rng=h))
    assert r.mean() > 0.85 and (r > 1.0).sum() <= 2


def test_e2_gdp_false_alarm_on_randomized_response():
    """Documented limitation: RR is not mu-GDP, so E2-GDP overshoots."""
    r = _repeat(lambda g, h: e2_eps(*rr_runs(10_000, 1.0, g), DELTA, rng=h), seeds=5)
    assert (r > 1.0).all()


def test_curve_family_matches_closed_form_e2():
    fam = gdp_family(DELTA)
    r = _repeat(lambda g, h: [e2_eps(*gaussian_runs(10_000, 1.0, g), DELTA, rng=h),
                              e2_curve_eps(fam, *gaussian_runs(10_000, 1.0, g), rng=h)], seeds=6)
    assert np.all(r[:, 1] <= TRUE_GAUSS + 1e-6)
    assert np.abs(r[:, 0] - r[:, 1]).mean() < 0.5


def test_claimed_curve_envelope_recovers_gaussian():
    from scipy.stats import norm
    c = ClaimedCurve.from_eps_of_delta(lambda d: gdp_eps(1.0, d))
    x = np.linspace(0.05, 0.95, 10)
    assert np.all(c(x) <= norm.cdf(norm.isf(x) - 1.0) + 1e-9)    # never above the true curve
    assert np.max(norm.cdf(norm.isf(x) - 1.0) - c(x)) < 0.01     # and close to it


def test_violates_flags_a_bug():
    c = ClaimedCurve.from_eps_of_delta(lambda d: gdp_eps(1.0, d))   # claim: mu = 1
    rng = np.random.default_rng(0)
    si, so = gaussian_runs(5_000, 2.0, rng)                          # truth: mu = 2
    assert violates(c, si, so, tau=1.0)[0]
    si, so = gaussian_runs(5_000, 1.0, rng)
    assert not violates(c, si, so, tau=0.5)[0]


def test_e3_perfect_guesses_finite():
    """5000 correct guesses: reject eps while p^5000 <= 0.05, i.e. p <= 0.05**(1/5000)."""
    S = np.ones(5000, dtype=int)
    p = 0.05 ** (1 / 5000)
    assert abs(e3_eps(S, S.copy(), delta=0.0) - np.log(p / (1 - p))) < 1e-3


def test_e3_split_and_preset_valid_on_rr():
    r = _repeat(lambda g, h: [e3_eps_split(*rr_one_run(4_000, 1.0, g), DELTA, rng=h),
                              e3_eps_preset(*rr_one_run(4_000, 1.0, g), ks=[200, 600, 2000], delta=DELTA)])
    assert (r > 1.0).sum(0).max() <= 2
    assert r.mean(0).min() > 0.6


def test_e3_gaussian_below_truth():
    r = _repeat(lambda g, h: e3_eps_split(*gaussian_one_run(4_000, 1.0, g), DELTA, rng=h), seeds=10)
    assert np.all(r < TRUE_GAUSS)


def _need_onerun():
    from dp_audit_survey.bounds.e4 import _import_onerun
    try:
        _import_onerun()
    except ImportError:
        pytest.skip("onerun not available: clone it into external/ (see bounds/e4.py)")


def test_e4_wrapper_gaussian_one_run():
    _need_onerun()
    from dp_audit_survey.bounds.e4 import e4_eps, counts_from_scores
    S, scores = gaussian_one_run(10_000, 1.0, np.random.default_rng(0))
    n, r, u = counts_from_scores(S, scores, 2_500)
    assert n == 10_000 and r == 2_500 and 0 < u < r
    e_g = e4_eps(S, scores, 2_500, family="gaussian", delta=DELTA)
    e_d = e4_eps(S, scores, 2_500, family="eps_delta", delta=DELTA)
    assert 0 < e_d <= e_g <= TRUE_GAUSS + 0.1


def test_e4_wrapper_rr_one_run():
    _need_onerun()
    from dp_audit_survey.bounds.e4 import e4_eps
    S, scores = rr_one_run(10_000, 1.0, np.random.default_rng(0))
    assert 0.8 < e4_eps(S, scores, 10_000, family="eps_delta", delta=DELTA) <= 1.0


def test_fine_ranking_breaks_grid_ties_safely():
    """Points on the exact mu = 1 Gaussian curve: the coarse grid ties many of them; the fine
    re-ranking never lowers a point, never passes the previous grid level, nor the truth."""
    from scipy.stats import norm
    fam = gdp_family(DELTA, inv_mus=np.geomspace(0.05, 20, 30))      # coarse on purpose
    fpr = np.linspace(0.01, 0.6, 60)
    fnr = norm.cdf(norm.ppf(1 - fpr) - 1.0) + 1e-3                   # just above the true curve
    coarse, fine = fam.eps_lower(fpr, fnr), fam.eps_lower_fine(fpr, fnr, 32)
    assert np.all(fine >= coarse - 1e-12) and fine.max() <= TRUE_GAUSS + 1e-6
    k = int(np.flatnonzero(fam.eps_at_target == coarse.max())[0])
    assert fine.max() < fam.eps_at_target[k - 1]                     # stays inside the bracket
    assert fine.max() > coarse.max() + 0.1                           # and actually helps here
