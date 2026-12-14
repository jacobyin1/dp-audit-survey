import numpy as np
from dp_audit_survey.audits.shared import cp_upper, error_rates, _split, valid_cuts



# ---------- one claimed curve ----------
class ClaimedCurve:
    """f(fpr) = max over (eps_k, delta_k) of the two DP lines. Any set of pairs is
    safe: each line is a true guarantee, so more pairs only make f tighter."""

    def __init__(self, eps, delta):
        eps, delta = np.asarray(eps, dtype=float), np.asarray(delta, dtype=float)
        keep = np.isfinite(eps) & (delta < 1)
        self.eps, self.delta = eps[keep], delta[keep]

    @classmethod
    def from_eps_of_delta(cls, eps_of_delta, deltas=np.concatenate([np.logspace(-14, -1, 50), np.linspace(0.12, 0.999, 30)])):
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
    fpr = cp_upper(np.sum(s_out > tau), len(s_out), alpha / 2)
    fnr = cp_upper(np.sum(s_in <= tau), len(s_in), alpha / 2)
    return bool(fnr < curve(fpr)), float(fpr), float(fnr)


# ---------- a family of curves (one per noise level) ----------
class CurveFamily:
    """params: noise levels, larger = more private.
    make(p) returns (ClaimedCurve, eps at delta_target) for noise level p."""

    def __init__(self, make, params, delta_target):
        self.params = np.sort(np.asarray(params, dtype=float))
        built = [make(p, delta_target) for p in self.params]
        self.curves = [c for c, _ in built]
        self.eps_at_target = np.array([e for _, e in built])

    def eps_lower(self, fpr, fnr):
        """Smallest refuted noise level -> its eps. Vectorised over points."""
        fpr, fnr = np.atleast_1d(fpr), np.atleast_1d(fnr)
        F = np.stack([c(fpr) for c in self.curves])          # (n_params, n_points)
        refuted = F > fnr[None, :]                           # claim beaten by the attack
        # refuted claims form an upper set in the noise level; take its smallest member
        first = np.where(refuted.any(0), refuted.argmax(0), -1)
        return np.where(first >= 0, self.eps_at_target[np.maximum(first, 0)], 0.0)


def e2_curve_eps(family, s_in, s_out, alpha=0.05, rng=None, max_cuts=500):
    rng = rng or np.random.default_rng()
    (ai, ao), (bi, bo) = _split(s_in, s_out, rng)
    # choose the cut on half A (try at most max_cuts evenly spaced cuts, for speed)
    fp, fn, n = error_rates(ai, ao)
    cand = np.flatnonzero(valid_cuts(ai, ao))
    cand = cand[np.unique(np.linspace(0, len(cand) - 1, max_cuts).astype(int))]
    e = family.eps_lower(cp_upper(fp[cand], n, alpha / 2), cp_upper(fn[cand], n, alpha / 2))
    a = int(cand[np.argmax(e)])
    s = np.sort(np.concatenate([ai, ao]))
    tau = s[0] - 1 if a == 0 else s[-1] + 1 if a == len(s) else (s[a - 1] + s[a]) / 2
    # evaluate on half B
    fpr = cp_upper(np.sum(bo > tau), len(bo), alpha / 2)
    fnr = cp_upper(np.sum(bi <= tau), len(bi), alpha / 2)
    return float(family.eps_lower(fpr, fnr)[0])