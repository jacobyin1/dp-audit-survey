import argparse
import time

import torch

from dp_audit_survey.accounting import calibrate_sigma, epsilon


def main():
    ap = argparse.ArgumentParser(description="Train a DP-SGD linear model on FashionMNIST.")
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256, help="expected batch size")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.0, help="tune this for Gate 1")
    ap.add_argument("--sampler", choices=["poisson", "shuffle"], default="poisson")
    ap.add_argument("--engine", choices=["plain", "lightning"], default="plain")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.engine == "lightning":
        return _lightning(args)

    from dp_audit_survey.dp_sgd import train_dpsgd, accuracy, linear_model
    from dp_audit_survey.mnist_dm import load_fashion_mnist_tensors

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Ytr, Xva, Yva = load_fashion_mnist_tensors(device=dev)
    N = len(Xtr)
    q = args.batch_size / N
    T = args.epochs * round(1 / q)
    sigma = calibrate_sigma(args.eps, q, T, args.delta)
    print(f"N={N} q={q:.5f} T={T} sigma={sigma:.3f} -> eps={epsilon(q, sigma, T, args.delta):.3f} "
          f"at delta={args.delta} ({args.sampler} sampling)")

    torch.manual_seed(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    model = linear_model().to(dev)
    t0 = time.time()
    train_dpsgd(model, Xtr, Ytr, q=q, T=T, C=args.C, sigma=sigma, lr=args.lr,
                sampler=args.sampler, generator=g,
                eval_fn=lambda m, t: print(f"  step {t}: val acc {accuracy(m, Xva, Yva):.4f}"),
                eval_every=round(1 / q))
    print(f"final val acc {accuracy(model, Xva, Yva):.4f}   ({time.time() - t0:.1f}s for one run)")


def _lightning(args):
    import lightning as L
    from dp_audit_survey.dp_sgd import DPModule
    from dp_audit_survey.mnist_dm import FashionMNISTDataModule

    dm = FashionMNISTDataModule(batch_size=args.batch_size, sampler=args.sampler, seed=args.seed)
    dm.prepare_data()
    dm.setup("fit")
    q, T = dm.q, args.epochs * dm.steps_per_epoch
    sigma = calibrate_sigma(args.eps, q, T, args.delta)
    print(f"q={q:.5f} T={T} sigma={sigma:.3f} -> eps={epsilon(q, sigma, T, args.delta):.3f}")
    m = DPModule(lr=args.lr, C=args.C, sigma=sigma, q=q, n_train=dm.n_train)
    trainer = L.Trainer(max_steps=T, max_epochs=args.epochs)   # exactly T steps: eps depends on T
    trainer.fit(m, datamodule=dm)
