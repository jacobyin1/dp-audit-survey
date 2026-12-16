"""Training engines: one interface, three implementations of the same DP-SGD.

  batched   : closed-form linear model, many runs in one batched matmul per step
              (training/batched.py). Linear model and Poisson sampling only.
  plain     : dp_sgd.train_dpsgd, a plain loop on tensors. Any model.
  lightning : training/lightning.py (DPModule + Trainer). Any model; logs and
              checkpoints in the Hydra run directory.

All three: Poisson sampling with rate q, denominator q * |D| (extra examples such as
canaries do not change it), exactly T steps, the same initial weights for a given
init_seed. With q = 1 and sigma = 0 they give identical weights (tests/test_engines.py).
"""
import time

import torch

from dp_audit_survey.training.data import Data  # noqa: F401  (re-exported for callers)
from dp_audit_survey.training.dp_sgd import MODELS

ENGINES = ("batched", "plain", "lightning")


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve(name, task, supported):
    """engine=auto -> lightning for training, else the audit's first supported engine.
    supported: the audit's engines ([] = the audit does not train, e.g. simulations)."""
    if task == "audit" and not supported:
        return "none"
    if name == "auto":
        return "lightning" if task == "train" else supported[0]
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; choose from {ENGINES}")
    if task == "audit" and name not in supported:
        raise ValueError(f"this audit supports engines {list(supported)}, not {name!r}")
    return name


def new_model(model_name, init_seed):
    torch.manual_seed(init_seed)                          # same start for every engine and run
    return MODELS[model_name]()


def fit(engine, model_name, data, hp, *, seed, init_seed=0, extra=None, sampler="poisson",
        out_dir=None, validate=False, progress_bar=False):
    """Train one model on D (+ extra examples) with DP-SGD hyperparameters hp
    (q, T, C, sigma, lr). Returns (model on the training device, seconds)."""
    t0 = time.time()
    model = new_model(model_name, init_seed)
    dev = device()
    if engine == "lightning":
        from dp_audit_survey.training.lightning import fit_lightning
        model = fit_lightning(model, *data.cpu, hp, seed=seed, extra=extra, sampler=sampler,
                              out_dir=out_dir, validate=validate, progress_bar=progress_bar)
    elif engine == "plain":
        from dp_audit_survey.training.dp_sgd import train_dpsgd
        Xtr, Ytr, _, _ = data.on(dev)
        if extra is not None:
            Xtr, Ytr = torch.cat([Xtr, extra[0].to(dev)]), torch.cat([Ytr, extra[1].to(dev)])
        model = model.to(dev)
        train_dpsgd(model, Xtr, Ytr, n_base=data.n, sampler=sampler,
                    generator=torch.Generator(device=dev).manual_seed(seed), **hp)
    elif engine == "batched":
        if model_name != "linear" or sampler != "poisson":
            raise ValueError("the batched engine supports only the linear model with Poisson sampling")
        from dp_audit_survey.training.batched import train_linear_runs
        Xtr, Ytr, _, _ = data.on(dev)
        cx, cy = extra if extra is not None else (Xtr[:0], Ytr[:0])
        lin = model[1].to(dev)
        with torch.no_grad():
            W, b = train_linear_runs(Xtr, Ytr, torch.ones(1, len(cx), dtype=torch.bool, device=dev),
                                     cx.to(dev), cy.to(dev), W0=lin.weight, b0=lin.bias,
                                     generator=torch.Generator(device=dev).manual_seed(seed), **hp)
            lin.weight.copy_(W[0]); lin.bias.copy_(b[0])
        model = model.to(dev)
    else:
        raise ValueError(engine)
    return model, time.time() - t0
