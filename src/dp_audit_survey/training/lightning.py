"""DP-SGD with Lightning: the `lightning` engine (see engines.py).

Hydra owns the configuration; this module only receives objects. Lightning is
imported here and nowhere else, so code that does not train with it never loads it.

Same algorithm as the plain loop: Poisson sampling with rate q (each epoch is
round(1/q) batches), dp_sgd_step with denominator q * |D|, exactly T steps.
The DP noise uses the global RNG, so fit_lightning seeds it with seed_everything.
"""
import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset

from dp_audit_survey.training.dp_sgd import dp_sgd_step, linear_model
from dp_audit_survey.training.sampling import PoissonBatchSampler


class DPModule(L.LightningModule):
    def __init__(self, model=None, lr=0.1, C=1.0, sigma=1.0, q=None, n_train=None):
        super().__init__()
        if q is None or n_train is None:
            raise ValueError("pass q and n_train: the step divides by the expected batch size q*n_train")
        self.save_hyperparameters(ignore=["model"])
        self.model = linear_model() if model is None else model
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
        self.log("val_acc", (self.model(x).argmax(1) == y).float().mean(), batch_size=len(y))

    def configure_optimizers(self):
        return torch.optim.SGD(self.model.parameters(), lr=self.hparams.lr)


class _Tensors(Dataset):
    """Whole batches by fancy indexing (__getitems__), instead of one image at a time."""

    def __init__(self, X, Y):
        self.X, self.Y = X, Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]

    def __getitems__(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long)
        return self.X[idx], self.Y[idx]


def _batch(b):
    return b                                              # __getitems__ already returns a batch


class TensorDataModule(L.LightningDataModule):
    """Training set = D plus optional extra examples (canaries); q = batch_size / |D|.
    sampler: "poisson" (matches the accountant) or "shuffle" (bug variant)."""

    def __init__(self, Xtr, Ytr, Xva, Yva, *, q, steps_per_epoch, sampler="poisson", seed=0, extra=None):
        super().__init__()
        if extra is not None and len(extra[0]):
            Xtr, Ytr = torch.cat([Xtr, extra[0].to(Xtr)]), torch.cat([Ytr, extra[1].to(Ytr)])
        self.train_set, self.val_set = _Tensors(Xtr, Ytr), _Tensors(Xva, Yva)
        self.q, self.steps, self.sampler, self.seed = q, steps_per_epoch, sampler, seed
        self.n_base = len(Xtr) - (0 if extra is None else len(extra[0]))

    def train_dataloader(self):
        if self.sampler == "poisson":
            bs = PoissonBatchSampler(len(self.train_set), self.q, self.steps, seed=self.seed)
            return DataLoader(self.train_set, batch_sampler=bs, collate_fn=_batch)
        return DataLoader(self.train_set, batch_size=round(self.q * self.n_base), shuffle=True,
                          drop_last=True, collate_fn=_batch,
                          generator=torch.Generator().manual_seed(self.seed))

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=1024, collate_fn=_batch)


def fit_lightning(model, Xtr, Ytr, Xva, Yva, hp, *, seed, extra=None, sampler="poisson",
                  out_dir=None, validate=False, progress_bar=False):
    """Train `model` on D (+ extra) for exactly hp["T"] steps. Returns the trained model.
    Tensors may live on the CPU; Lightning moves each batch to the model's device."""
    from lightning.pytorch.loggers import CSVLogger

    L.seed_everything(seed, verbose=False)
    q, T = hp["q"], hp["T"]
    spe = round(1 / q)
    if T % spe:
        raise ValueError(f"T={T} must be a whole number of epochs of {spe} steps")
    dm = TensorDataModule(Xtr, Ytr, Xva, Yva, q=q, steps_per_epoch=spe, sampler=sampler,
                          seed=seed, extra=extra)
    module = DPModule(model, lr=hp["lr"], C=hp["C"], sigma=hp["sigma"], q=q, n_train=dm.n_base)

    class PrintVal(L.Callback):
        def on_validation_epoch_end(self, trainer, _):
            print(f"  epoch {trainer.current_epoch}: val acc {trainer.callback_metrics['val_acc']:.4f}")

    trainer = L.Trainer(
        max_steps=T, max_epochs=T // spe,                 # exactly T steps: eps depends on T
        default_root_dir=out_dir, logger=CSVLogger(out_dir, name="lightning") if out_dir else False,
        enable_checkpointing=False, enable_progress_bar=progress_bar, enable_model_summary=False,
        num_sanity_val_steps=0, limit_val_batches=1.0 if validate else 0,
        callbacks=[PrintVal()] if validate else [])
    trainer.fit(module, datamodule=dm)
    if trainer.global_step != T:
        raise RuntimeError(f"Lightning ran {trainer.global_step} steps, expected {T}")
    return module.model
