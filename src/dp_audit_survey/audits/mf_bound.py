"""E2 against the accountant's own trade-off curve (Nasr et al. 2023, Alg. 4,
taking the max over lines).

  violates(...)    yes/no test of a claimed curve. Valid for ANY mechanism.
  e2_curve_eps()   eps lower bound. Valid if the true mechanism is in the family
                   you pass (e.g. same q and T, unknown noise multiplier).
"""
import numpy as np

from dp_audit_survey.audits.shared import cp_upper, error_rates, _split, valid_cuts, tau_at, rates_at

DELTAS = np.concatenate([np.logspace(-14, -1, 50), np.linspace(0.12, 0.999, 30)])


# ---------- one claimed curve ----------
class ClaimedCurve:
    """f(fpr) = max over (eps_k, delta_k) of the two DP lines. Any set of pairs is
    safe: each line is a true guarantee, so more pairs only make f tighter."""

    def __init__(self, eps, delta):
        eps, delta = np.asarray(eps, dtype=float), np.asarray(delta, dtype=float)
        keep = np.isfinite(eps) & (delta < 1)
        self.eps, self.delta = eps[keep], delta[keep]

    @classmethod
    def from_eps_of_delta(cls, eps_of_delta, deltas=DELTAS):
        """Any accountant that answers 'eps for this delta' (e.g. PLDAccountant.get_epsilon)."""
        return cls([eps_of_delta(d) for d in deltas], deltas)

    @classmethod
    def from_delta_of_eps(cls, delta_of_eps, eps_grid=np.linspace(0, 30, 301)):
        """Faster when the accountant takes an array of eps (PLD get_delta_for_epsilon)."""
        return cls(eps_grid, delta_of_eps(eps_grid))

    def __call__(self, fpr):
        x = np.asarray(fpr, dtype=float)[..., None]
        E, D = self.eps, self.delta
        with np.errstate(over="ignore", invalid="ignore"):
            steep = 1 - D - np.exp(E) * x            # from P[in-world in S] <= e^eps P[out-world in S] + delta
            flat = np.exp(-E) * (1 - D - x)          # same, applied to the complement of S
        return np.max(np.maximum(0, np.fmax(steep, flat)), axis=-1)


def violates(curve, s_in, s_out, tau, alpha=0.05):
    """Yes/no: does the attack at threshold tau beat the claimed curve?
    tau must be chosen WITHOUT looking at these scores."""
    fpr, fnr = rates_at(s_in, s_out, tau, alpha)
    return bool(fnr < curve(fpr)), fpr, fnr


# ---------- a family of curves (one per noise level) ----------
class CurveFamily:
    """params: noise levels, larger = more private.
    make(p, delta_target) returns (ClaimedCurve, eps at delta_target) for noise level p."""

    def __init__(self, make, params, delta_target):
        self.make, self.delta_target = make, delta_target
        self.params = np.sort(np.asarray(params, dtype=float))
        built = [make(p, delta_target) for p in self.params]
        self.curves = [c for c, _ in built]
        self.eps_at_target = np.array([e for _, e in built])

    def eps_lower(self, fpr, fnr):
        """Smallest refuted grid noise level -> its eps. Vectorised over points.
        Rounds DOWN to a grid point; e2_curve_eps refines the final answer."""
        fpr, fnr = np.atleast_1d(fpr), np.atleast_1d(fnr)
        F = np.stack([c(fpr) for c in self.curves])          # (n_params, n_points)
        refuted = F > fnr[None, :]                           # claim beaten by the attack
        # refuted claims form an upper set in the noise level; take its smallest member
        first = np.where(refuted.any(0), refuted.argmax(0), -1)
        return np.where(first >= 0, self.eps_at_target[np.maximum(first, 0)], 0.0)

    def refine(self, fpr, fnr, iters=12):
        """Bisect between the last unrefuted and first refuted grid levels.
        Returns the eps of a refuted level, so the answer stays on the safe side."""
        refuted = np.array([c(fpr) > fnr for c in self.curves]).ravel()
        if not refuted.any():
            return 0.0
        k = int(refuted.argmax())
        if k == 0:
            return float(self.eps_at_target[0])              # leakier than the whole grid: widen it
        lo, hi, e_hi = self.params[k - 1], self.params[k], self.eps_at_target[k]
        for _ in range(iters):
            mid = np.sqrt(lo * hi)
            c, e = self.make(mid, self.delta_target)
            if c(fpr) > fnr:
                hi, e_hi = mid, e
            else:
                lo = mid
        return float(e_hi)


def e2_curve_eps(family, s_in, s_out, alpha=0.05, rng=None, max_cuts=500, refine=True):
    rng = rng or np.random.default_rng()
    (ai, ao), (bi, bo) = _split(s_in, s_out, rng)
    # choose the cut on half A (try at most max_cuts evenly spaced cuts, for speed)
    fp, fn, n = error_rates(ai, ao)
    cand = np.flatnonzero(valid_cuts(ai, ao))
    cand = cand[np.unique(np.linspace(0, len(cand) - 1, max_cuts).astype(int))]
    e = family.eps_lower(cp_upper(fp[cand], n, alpha / 2), cp_upper(fn[cand], n, alpha / 2))
    tau = tau_at(ai, ao, int(cand[np.argmax(e)]))
    # evaluate on half B
    fpr, fnr = rates_at(bi, bo, tau, alpha)
    return family.refine(fpr, fnr) if refine else float(family.eps_lower(fpr, fnr)[0])


# ---------- ready-made families ----------
def dpsgd_family(q, T, delta_target, sigmas=np.geomspace(0.3, 20, 80)):
    """Poisson-subsampled Gaussian, T steps, PLD accountant."""
    from dp_audit_survey.accounting import dpsgd_pld

    def make(sigma, dt):
        pld = dpsgd_pld(q, sigma, T)
        return ClaimedCurve.from_delta_of_eps(pld.get_delta_for_epsilon), pld.get_epsilon_for_delta(dt)
    return CurveFamily(make, sigmas, delta_target)


def gdp_family(delta_target, inv_mus=np.geomspace(0.05, 20, 80)):
    """Plain Gaussian family; param = 1/mu so that larger = more private."""
    from dp_audit_survey.audits.multi_bound import gdp_eps

    def make(p, dt):
        e = lambda d: gdp_eps(1 / p, d)
        return ClaimedCurve.from_eps_of_delta(e), e(dt)
    return CurveFamily(make, inv_mus, delta_target)
