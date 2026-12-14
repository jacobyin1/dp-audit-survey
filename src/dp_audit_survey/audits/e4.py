"""E4: Xiang et al., Tight Privacy Audit in One Run (to appear, IEEE S&P 2027).

Wraps the authors' `onerun` library. It is not on PyPI and has no packaging:
clone https://github.com/zihangxiang/tight-privacy-audit-in-one-run and put the
clone's folder on PYTHONPATH (it needs only numpy and scipy).

The library turns (n canaries, r released guesses, u mistakes) into an eps
lower bound by bisecting over a FAMILY of null mechanisms:
  family="eps_delta" : the plain (eps, delta) channel; assumes nothing beyond the
                       claim (the one-run analogue of E1/E3).
  family="gaussian"  : mu-GDP; assumes the Gaussian shape (one-run E2-GDP).
As with E2, the number is only trustworthy if the mechanism is in the family.

Points to check (see the paper): the tail is computed for n INDEPENDENT channels
and for guesses ranked by the true likelihood ratio. Real one-run DP-SGD canaries
share one model, and real scores only approximate the likelihood ratio, so
measure validity with repeated seeds rather than assuming it.
"""
import numpy as np


def counts_from_scores(S, scores, r, center=None):
    """Guess 'in' above `center`, 'out' below; confidence = distance from it.
    Release the r most confident guesses. Returns (n, r, u). `center` must not
    depend on S. Default: the mean of all scores (output only). With half the
    canaries in, that is the midpoint between the two worlds' means, and unlike
    the median it does not land on a score value when scores are discrete."""
    S, scores = np.asarray(S), np.asarray(scores, dtype=float)
    center = scores.mean() if center is None else center
    guess = np.where(scores > center, 1, -1)
    top = np.argsort(np.abs(scores - center))[-r:]
    return len(S), int(r), int(np.sum(guess[top] != S[top]))


def e4_eps(S, scores, r, family="eps_delta", delta=1e-5, confidence=0.95, center=None):
    import onerun as oa                                   # see module docstring

    families = {
        "eps_delta": lambda t: oa.eps_delta(t, delta=delta),
        "gaussian": lambda t: oa.gaussian(t),
    }
    n, r, u = counts_from_scores(S, scores, r, center)
    eps, theta = oa.epsilon_lower_bound(families[family], errors=u, r=r, n=n,
                                        delta=delta, confidence=confidence, warn=False)
    if family == "eps_delta":
        # In this family the null's eps at the target delta IS theta. The library's
        # eps_from_delta can return 200 here: delta(theta) comes out a few ulps above
        # delta, so its bisection runs to the cap. Use theta directly.
        eps = theta if eps > 0 else 0.0
    return float(eps)
