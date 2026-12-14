import lightning
import torch
from torch import nn
import torch.nn.functional as F


def dp_sgd_loop(model, optim, x, y, C=1.0, sigma=1.0):
    params = [p for p in model.parameters() if p.requires_grad]
    summed = [torch.zeros_like(p) for p in params]

    for i in range(x.size(0)):
        optim.zero_grad()
        y_pred = model(x[i:i+1])
        l = F.cross_entropy(y_pred, y[i:i+1])
        l.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), C)

        for s, p in zip(summed, params):
            s += p.grad

    for s, p in zip(summed, params):
        p.grad = (s + torch.randn_like(s) * sigma * C) / x.size(0)

    optim.step()


def dp_sgd_vmap(model, optim, x, y, C=1.0, sigma=1.0):
    params = {k: v.detach() for k, v in model.named_parameters() if v.requires_grad}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def l(p_in, xi, yi):
        y_pred = torch.func.functional_call(model, (p_in, buffers), args=(xi.unsqueeze(0),))
        return F.cross_entropy(y_pred, yi.unsqueeze(0))

    grads = torch.vmap(torch.func.grad(l), in_dims=(None, 0, 0), out_dims=0)(params, x, y)

    norms = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in grads.values()))
    for name, p in model.named_parameters():
        if name in grads:
            g = grads[name]
            g_clip = g * (C / norms).clip(max=1).view(-1, *([1] * (g.ndim - 1))) # (B, m, n)
            p.grad = (g_clip.sum(0) + torch.randn_like(g_clip) * C * sigma) / x.size(0)

    optim.step()


class DPModule(lightning.LightningModule):
    def __init__(self, lr=1e-3, C=1.0, sigma=1.0):
        super().__init__()
        self.model = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
        self.save_hyperparameters()
        self.automatic_optimization = False

    def training_step(self, batch, batch_idx):
        x, y = batch
        dp_sgd_loop(self.model, self.optimizers(), x, y, self.hparams.C, self.hparams.sigma)


    def configure_optimizers(self):
        return torch.optim.SGD(self.model.parameters(), lr=self.hparams.lr)




    