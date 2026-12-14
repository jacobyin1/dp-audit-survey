import numpy as np
from scipy.stats import beta

from dp_audit_survey.audits.shared import error_rates, cp_upper, valid_cuts, _split



def _eps_from_rates(fpr, fnr, delta):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.fmax(np.log((1 - fpr - delta) / fnr), np.log((1 - fnr - delta) / fpr))


def best_tau(s_in, s_out, delta=1e-5, alpha=0.05):
    fp, fn, n = error_rates(s_in, s_out)
    fpr, fnr = cp_upper(fp, n, alpha), cp_upper(fn, n, alpha)
    e = _eps_from_rates(cp_upper(fp, n, alpha / 2), cp_upper(fn, n, alpha / 2), delta)
    e = np.where(valid_cuts(s_in, s_out), e, np.nan)
    a = int(np.nanargmax(e))

    s = np.sort(np.concatenate([s_in, s_out]))
    if a == 0:
        return s[0] - 1.0
    if a == len(s):
        return s[-1] + 1.0
    return (s[a - 1] + s[a]) / 2   


def e1_eps(s_in, s_out, delta=1e-5, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng()
    (ai, ao), (bi, bo) = _split(s_in, s_out, rng)
    tau = best_tau(ai, ao, delta, alpha)
    fpr = cp_upper(np.sum(bo > tau), len(bo), alpha / 2)
    fnr = cp_upper(np.sum(bi <= tau), len(bi), alpha / 2)
    return float(max(0.0, _eps_from_rates(fpr, fnr, delta)))




