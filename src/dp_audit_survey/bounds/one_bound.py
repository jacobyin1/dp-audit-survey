"""E3: one-run audit, Steinke, Nasr & Jagielski (NeurIPS 2023).

S: true membership bits (+1 in, -1 out), one per canary.
Guesses: +1 for the k_plus highest scores, -1 for the k_minus lowest, 0 = abstain.

Choosing k after seeing the result is NOT valid. Use one of:
  e3_eps_split  : choose k on half of the canaries, audit the other half.
  e3_eps_preset : a few k fixed in advance, each tested at beta/len(ks) (union bound).
"""
import warnings

import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq

EPS_CAP = 64.0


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
    """S: true bits (+1/-1), T: guesses (+1/0/-1). Largest eps rejected at level beta.
    m counts ALL canaries, including abstentions: each one costs delta budget."""
    r = int(np.sum(np.abs(T)))
    v = int(np.sum(np.maximum(0, T * S)))
    m = len(S)
    if r == 0 or e3_pvalue(0.0, r, v, m, delta) > beta_level:
        return 0.0
    hi = 1.0
    while e3_pvalue(hi, r, v, m, delta) <= beta_level:
        if hi >= EPS_CAP:
            # still rejected at the cap: eps >= EPS_CAP is a valid (if understated) bound
            warnings.warn(f"E3: eps still rejected at {EPS_CAP}; reporting the cap")
            return EPS_CAP
        hi *= 2
    return brentq(lambda e: e3_pvalue(e, r, v, m, delta) - beta_level, 0.0, hi)


def _k_grid(m):
    return np.unique(np.geomspace(1, max(1, m // 2), 16).astype(int))


def e3_eps_split(S, scores, delta=1e-5, beta_level=0.05, rng=None, ks=None):
    """Pick k (= k_plus = k_minus) on canary half A, audit half B with it.
    Valid: holding A's bits fixed, the mechanism is still DP in B's bits, and
    the guesses on B may depend on anything about A."""
    rng = rng or np.random.default_rng()
    S, scores = np.asarray(S), np.asarray(scores)
    idx = rng.permutation(len(S))
    A, B = idx[: len(S) // 2], idx[len(S) // 2:]
    ks = _k_grid(len(A)) if ks is None else np.asarray(ks)
    best = max(ks, key=lambda k: e3_eps(S[A], guesses_from_scores(scores[A], k, k), delta, beta_level))
    kB = max(1, round(best * len(B) / len(A)))
    return e3_eps(S[B], guesses_from_scores(scores[B], kB, kB), delta, beta_level)


def e3_eps_preset(S, scores, ks, delta=1e-5, beta_level=0.05):
    """All canaries; each k in `ks` (fixed BEFORE seeing results) is tested at
    beta/len(ks), so the max over them is still valid at level beta."""
    S, scores = np.asarray(S), np.asarray(scores)
    b = beta_level / len(ks)
    return max(e3_eps(S, guesses_from_scores(scores, k, k), delta, b) for k in ks)
