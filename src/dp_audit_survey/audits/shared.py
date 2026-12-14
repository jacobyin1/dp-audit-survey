import numpy as np
from scipy.stats import beta


def cp_upper(k, n, alpha=0.05):
    k = np.asarray(k)
    return np.where(k >= n, 1.0, beta.ppf(1 - alpha, k + 1, n - k))


def error_rates(s_in, s_out):
    n = len(s_in)
    lab = np.concatenate([np.ones(n), np.zeros(n)])[np.argsort(np.concatenate([s_in, s_out]))]
    fn = np.concatenate([[0], np.cumsum(lab)])            # in-runs at or below tau
    fp = n - np.concatenate([[0], np.cumsum(1 - lab)])    # out-runs above tau
    return fp, fn, n


def _split(s_in, s_out, rng):
    a, b = rng.permutation(len(s_in)), rng.permutation(len(s_out))
    h = len(s_in) // 2
    return (s_in[a[:h]], s_out[b[:h]]), (s_in[a[h:2*h]], s_out[b[h:2*h]])


def valid_cuts(s_in, s_out):
    """Cut a is only a real threshold if it doesn't split a run of tied scores."""
    s = np.sort(np.concatenate([s_in, s_out]))
    ok = np.ones(len(s) + 1, dtype=bool)
    ok[1:-1] = s[1:] != s[:-1]
    return ok