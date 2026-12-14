import lightning
import torch
from torch import nn
import torch.nn.functional as F

from dp_audit_survey.sampling import poisson_batches, shuffled_batches


# ---------- one DP-SGD step ----------
def per_example_grads(model, x, y, loss_fn=F.cross_entropy):
    """{param name: tensor of shape (B, *param.shape)} via vmap."""
    params = {k: v.detach() for k, v in model.named_parameters() if v.requires_grad}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def loss(p_in, xi, yi):
        out = torch.func.functional_call(model, (p_in, buffers), args=(xi.unsqueeze(0),))
        return loss_fn(out, yi.unsqueeze(0))

    return torch.vmap(torch.func.grad(loss), in_dims=(None, 0, 0))(params, x, y)


def clip_and_sum(grads, C, clip=True):
    """Clip each example's whole gradient to norm C, then sum over the batch."""
    norms = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in grads.values()))   # (B,)
    factor = (C / (norms + 1e-12)).clamp(max=1.0) if clip else torch.ones_like(norms)
    return {k: (g * factor.view(-1, *([1] * (g.ndim - 1)))).sum(0) for k, g in grads.items()}


def dp_sgd_step(model, x, y, *, C, sigma, denom, generator=None, clip=True, canary=None):
    """Sets p.grad = (sum of clipped grads [+ canary] + N(0, sigma^2 C^2 I)) / denom.

    denom: use the EXPECTED batch size q*N under Poisson sampling. Dividing by the
           realised batch size makes the update depend on how many examples were
           sampled, which the standard analysis does not cover.
    canary: optional {param name: tensor}, an extra (already clipped) gradient added
           before the noise, for gradient-canary audits.
    Returns the privatized SUM (before dividing), which white-box audits score.
    """
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if x.shape[0] > 0:
        summed = clip_and_sum(per_example_grads(model, x, y), C, clip)
    else:                                                    # an empty Poisson batch
        summed = {k: torch.zeros_like(v) for k, v in params.items()}
    if canary is not None:
        for k, g in canary.items():
            summed[k] = summed[k] + g
    noisy = {}
    for k, p in params.items():
        noise = torch.randn(p.shape, generator=generator, device=p.device, dtype=p.dtype)
        noisy[k] = summed[k] + noise * (sigma * C)           # one noise draw per parameter, not per example
        p.grad = noisy[k] / denom
    return noisy


def dp_sgd_loop(model, optim, x, y, C=1.0, sigma=1.0, denom=None):
    """Slow per-example reference implementation (used in tests to check the vmap step)."""
    params = [p for p in model.parameters() if p.requires_grad]
    summed = [torch.zeros_like(p) for p in params]
    for i in range(x.size(0)):
        optim.zero_grad()
        F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]).backward()
        torch.nn.utils.clip_grad_norm_(params, C)
        for s, p in zip(summed, params):
            s += p.grad
    denom = x.size(0) if denom is None else denom
    for s, p in zip(summed, params):
        p.grad = (s + torch.randn_like(s) * sigma * C) / denom
    optim.step()


# ---------- fast training loop (use this for multi-run audits) ----------
def train_dpsgd(model, X, Y, *, q, T, C, sigma, lr, sampler="poisson",
                generator=None, eval_fn=None, eval_every=0):
    """Plain DP-SGD on tensors already on the device. Exactly T steps.
    sampler: "poisson" (what the accountant assumes) or "shuffle" (bug variant)."""
    N = X.shape[0]
    denom = q * N
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    if sampler == "poisson":
        batches = poisson_batches(N, q, T, generator, X.device)
    elif sampler == "shuffle":
        batches = shuffled_batches(N, round(q * N), T, generator, X.device)
    else:
        raise ValueError(sampler)
    for t, idx in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        dp_sgd_step(model, X[idx], Y[idx], C=C, sigma=sigma, denom=denom, generator=generator)
        opt.step()
        if eval_fn is not None and eval_every and t % eval_every == 0:
            eval_fn(model, t)
    return model


@torch.no_grad()
def accuracy(model, X, Y, batch=10_000):
    correct = sum((model(X[i:i + batch]).argmax(1) == Y[i:i + batch]).sum().item()
                  for i in range(0, len(X), batch))
    return correct / len(X)


def linear_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))


# ---------- Lightning version (handy for the CNN) ----------
class DPModule(lightning.LightningModule):
    def __init__(self, lr=0.1, C=1.0, sigma=1.0, q=None, n_train=None):
        super().__init__()
        if q is None or n_train is None:
            raise ValueError("pass q and n_train: the step divides by the expected batch size q*n_train")
        self.save_hyperparameters()
        self.model = linear_model()
        self.automatic_optimization = False

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        opt = self.optimizers()
        opt.zero_grad()
        h = self.hparams
        dp_sgd_step(self.model, x, y, C=h.C, sigma=h.sigma, denom=h.q * h.n_train)
        opt.step()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("val_acc", (self.model(x).argmax(1) == y).float().mean(), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.SGD(self.model.parameters(), lr=self.hparams.lr)
