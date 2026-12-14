import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq


def guesses_from_scores(scores, k_plus, k_minus):
    """+1 for the k_plus highest scores, -1 for the k_minus lowest, 0 otherwise."""
    t = np.zeros(len(scores), dtype=int)
    order = np.argsort(scores)
    if k_minus: t[order[:k_minus]] = -1
    if k_plus:  t[order[-k_plus:]] = 1
    return t

def e3_pvalue(eps, r, v, m, delta):
    """Steinke et al. Cor. 5.4: P[W >= v] <= f(v) + 2 m delta * max_i (f(v-i) - f(v)) / i."""
    p = np.exp(eps) / (1 + np.exp(eps))
    f = lambda x: binom.sf(np.ceil(x) - 1, r, p)
    fv = f(v)
    if delta == 0:
        return fv
    i = np.arange(1, m + 1)
    return fv + 2 * m * delta * np.max((f(v - i) - fv) / i)

def e3_eps(S, T, delta=1e-5, beta_level=0.05):
    """S: true bits (+1/-1), T: guesses (+1/0/-1). Largest eps rejected at level beta."""
    r = int(np.sum(np.abs(T)))
    v = int(np.sum(np.maximum(0, T * S)))
    m = len(S)
    if r == 0 or e3_pvalue(0.0, r, v, m, delta) > beta_level:
        return 0.0
    hi = 1.0
    while e3_pvalue(hi, r, v, m, delta) <= beta_level and hi < 50:
        hi *= 2
    return brentq(lambda e: e3_pvalue(e, r, v, m, delta) - beta_level, 0.0, hi)