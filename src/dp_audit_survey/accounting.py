"""Privacy accounting for DP-SGD with Poisson sampling (PLD accountant).

Adjacency: add/remove one example. For DP-SGD this is the same as zero-out
adjacency (the removed example's gradient becomes 0), which the project uses.
"""
from dp_accounting.pld import privacy_loss_distribution as pld_lib


def dpsgd_pld(q, sigma, T, discretization=1e-3):
    """PLD of T steps of the Poisson-subsampled Gaussian (noise multiplier sigma)."""
    return pld_lib.from_gaussian_mechanism(
        sigma, sampling_prob=q, use_connect_dots=True,
        value_discretization_interval=discretization,
    ).self_compose(T)


def epsilon(q, sigma, T, delta):
    return float(dpsgd_pld(q, sigma, T).get_epsilon_for_delta(delta))


def calibrate_sigma(target_eps, q, T, delta, lo=0.3, hi=50.0, tol=1e-3):
    """Smallest noise multiplier with epsilon(q, sigma, T, delta) <= target_eps.
    eps decreases as sigma grows, so bisect; returns the safe (larger) end."""
    if epsilon(q, hi, T, delta) > target_eps:
        raise ValueError(f"even sigma={hi} gives eps > {target_eps}; raise `hi`")
    if epsilon(q, lo, T, delta) <= target_eps:
        return lo
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if epsilon(q, mid, T, delta) <= target_eps:
            hi = mid
        else:
            lo = mid
    return hi


def dpsgd_schedule(eps, delta, batch_size, n, epochs):
    """q, T and sigma for DP-SGD with an EXPECTED batch size on n examples:
    q = batch_size / n, T = epochs * round(1 / q) steps, sigma calibrated to (eps, delta)."""
    q = batch_size / n
    T = epochs * round(1 / q)
    return q, T, calibrate_sigma(eps, q, T, delta)
