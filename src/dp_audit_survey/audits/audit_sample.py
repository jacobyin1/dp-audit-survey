"""Sample-canary audits of DP-SGD, black-box (final model) and white-box (every step).

Multi-run (E1, E2): train R runs on D + canary ("in") and R runs on D ("out"), with
Poisson sampling, exactly T steps, the same q, sigma, C and lr in both worlds. Score
each FINAL model on the canary -> (s_in, s_out).

One run (E3, E4): m canaries, each put into the training set independently with
probability 1/2 (S_i = +1 in, -1 out). Train ONE model, score every canary on it
-> (S, scores). Canaries differ in how the trained model treats them anyway, so the
default score subtracts each canary's mean score over `ref_runs` reference models
trained on D alone. The reference runs never see S, so the audit stays valid.

view "final" (BLACK-BOX), score: logit-scaled confidence of the final model,
phi = z_y - logsumexp(z_other) = log(p_y / (1 - p_y)). With ONE canary, any increasing
function of p_y (loss, p_y, phi) gives the same threshold tests, so the choice does not
change E1/E2; phi is just well scaled.

view "steps" (WHITE-BOX: every intermediate model, hence every privatized gradient sum
g~_t). At each step the attacker computes the canary's gradient g_t at the current
weights and projects the noisy sum onto its direction u_t = g_t / |g_t|:
  o_t = <g~_t, u_t> / (sigma C),   mu_t = min(|g_t|, C) / (sigma C)   (its clipped size)
and the score is sum_t log(1 - q + q exp(mu_t o_t - mu_t^2 / 2)) (runs.step_llr), the
gradient-canary test with the canary's own per-step strength. Out of the world o_t is
N(c_t, 1), where c_t = the other examples' clipped gradients along u_t; c_t is the same
in both worlds up to the canary's small effect on the weights, so it adds noise, never
invalidity. pc canaries point where the data barely does, so c_t is small for them.
Any score is valid for E1/E3; the ones that assume a curve family (E2, E4) are as
approximate as for black-box sample canaries.

Speed: training uses the batched engine (training/batched.py), which trains many
linear runs at once; it is the same algorithm as dp_sgd_step + SGD.
All runs start from the same fixed initialization (a public choice; it removes a
source of variance and does not affect the DP guarantee).

Run it through Hydra: uv run dp audit=blackbox | blackbox_onerun | whitebox | whitebox_onerun.
"""

import torch

from dp_audit_survey.audits.runs import multi_run, one_run, step_llr
from dp_audit_survey.training.batched import train_linear_runs
from dp_audit_survey.training.engines import new_model

N_CLASSES = 10


# ---------- canaries ----------
def make_canaries(kind, Xtr, Xva, Yva, m=1, index=0, label=None):
    """m canaries, none of them in the training set D.
    pc       : the m directions the training images use least (eigenvectors of the m
               smallest eigenvalues of X^T X / N), each scaled to the median image norm.
               Other examples barely move the weights along them, so a canary's effect on
               the final model is not trained away; being orthogonal, the canaries barely
               affect each other either. Labels i % 10 by default. They are a fixed function
               of D chosen before any run, so the DP guarantee still applies. Pixels can fall
               outside the range of real images (fine for an audit). m <= 784; about 280
               directions have eigenvalue < 0.03 (the largest is ~300).
    mislabel : validation images index .. index+m-1, each with a wrong label ((y + 1) % 10
               by default).
    ood      : an all-white image (out of distribution), label 0 by default. m = 1 only.
    mislabel and ood are realistic but weak: the data overlaps their direction and
    undoes their updates. Separation at eps 8, 300 runs/world: pc 0.77, mislabel 0.28,
    ood 0.18 (s.e. ~0.08); in one run with 700 canaries, mislabel ~0.
    Returns x of shape (m, 1, 28, 28) and y of shape (m,)."""
    dev = Xva.device
    if kind == "pc":
        Xf = Xtr.flatten(1)
        if m > Xf.shape[1]:
            raise ValueError(f"pc canaries: at most {Xf.shape[1]} orthogonal directions")
        _, vecs = torch.linalg.eigh(Xf.T @ Xf / len(Xf))
        x = (vecs[:, :m].T * Xf.norm(dim=1).median()).reshape(m, *Xtr.shape[1:])
        y = torch.arange(m, device=dev) % N_CLASSES if label is None else torch.full((m,), label, device=dev)
    elif kind == "mislabel":
        x, true = Xva[index:index + m], Yva[index:index + m]
        if len(x) < m:
            raise ValueError(f"only {len(x)} validation images from index {index}")
        y = (true + 1) % N_CLASSES if label is None else torch.full((m,), label, device=dev)
        if (y == true).any():
            raise ValueError("a mislabel canary needs a label different from the true one")
    elif kind == "ood":
        if m != 1:
            raise ValueError("ood: only one canary (they would all be the same image)")
        from dp_audit_survey.training.data import MEAN, STD
        x = torch.full_like(Xva[:1], (1.0 - MEAN) / STD)
        y = torch.tensor([0 if label is None else label], device=dev)
    else:
        raise ValueError(kind)
    return x, y.long()


def phi_from_logits(z, y):
    """log(p_y / (1 - p_y)) = z_y - logsumexp(z_other), computed stably.
    z (..., m, k) logits, y (m,) labels -> (..., m). Works for any model's outputs."""
    at_y = y.view(*([1] * (z.dim() - 2)), -1, 1).expand(*z.shape[:-1], 1)
    zy = z.gather(-1, at_y).squeeze(-1)
    return zy - torch.logsumexp(z.scatter(-1, at_y, -torch.inf), -1)


def phi_score(W, b, x, y):
    """phi of every run's final linear model on every canary.
    W (R, k, d), b (R, k), x (m, ...), y (m,) -> (R, m)."""
    m = x.shape[0]
    z = torch.einsum("rkd,md->rmk", W, x.reshape(m, -1)) + b[:, None, :]
    return phi_from_logits(z, y)


def _init(X, init_seed):
    lin = new_model("linear", init_seed)[1]              # the same start as every other engine
    return lin.weight.detach().to(X.device), lin.bias.detach().to(X.device)


VIEWS = ("final", "steps")


def _trainer(X, Y, canary_x, canary_y, *, q, T, C, sigma, lr, init_seed, view):
    """train_and_score(include (R, m), g) -> (R, m) scores of every run on every canary."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    W0, b0 = _init(X, init_seed)
    m = canary_x.shape[0]
    xf = canary_x.reshape(m, -1)
    xnorm = (xf.pow(2).sum(1) + 1).sqrt()                          # |g| = |e| * sqrt(|x|^2 + 1)
    onehot = torch.nn.functional.one_hot(canary_y, W0.shape[0]).to(W0.dtype)

    def train_and_score(include, g):
        llr = torch.zeros(include.shape, device=X.device)

        def hook(t, W, b, gW, gb, gG):
            e = torch.softmax(torch.einsum("rkd,md->rmk", W, xf) + b[:, None, :], -1) - onehot
            gnorm = e.norm(dim=-1) * xnorm                            # (R, m) unclipped norm
            along = (e * (torch.einsum("rkd,md->rmk", gW, xf) + gb[:, None, :])).sum(-1)
            o = along / (gnorm + 1e-12) / (sigma * C)
            llr.add_(step_llr(o, gnorm.clamp(max=C) / (sigma * C), q))

        W, b = train_linear_runs(X, Y, include, canary_x, canary_y, q=q, T=T, C=C,
                                 sigma=sigma, lr=lr, W0=W0, b0=b0, generator=g,
                                 step_hook=hook if view == "steps" else None)
        return llr if view == "steps" else phi_score(W, b, canary_x, canary_y)
    return train_and_score


def multi_run_sample(X, Y, canary_x, canary_y, *, n_runs, q, T, C, sigma, lr,
                     seed=0, init_seed=0, chunk=128, view="final"):
    """One canary (canary_x (1, ...), canary_y (1,)); n_runs per world.
    Returns (s_in, s_out) as numpy arrays (phi for view final, summed LLR for steps)."""
    tas = _trainer(X, Y, canary_x, canary_y, q=q, T=T, C=C, sigma=sigma, lr=lr,
                   init_seed=init_seed, view=view)
    return multi_run(lambda include, g: tas(include[:, None], g)[:, 0],
                     n_runs=n_runs, seed=seed, chunk=chunk, device=X.device)


def one_run_sample(X, Y, canary_x, canary_y, *, q, T, C, sigma, lr,
                   seed=0, init_seed=0, ref_runs=16, view="final"):
    """m canaries, each in with probability 1/2; ONE audited run plus ref_runs reference
    runs on D alone, trained together. Returns S (m,) in {+1, -1}, scores (m,) and the
    raw scores of the audited run and of the reference runs.
    scores = raw - (mean over reference runs), or raw if ref_runs == 0."""
    tas = _trainer(X, Y, canary_x, canary_y, q=q, T=T, C=C, sigma=sigma, lr=lr,
                   init_seed=init_seed, view=view)
    return one_run(tas, m=canary_x.shape[0], seed=seed, ref_runs=ref_runs, device=X.device)
