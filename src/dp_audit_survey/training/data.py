"""FashionMNIST as tensors: a fixed train/val split, loaded once, cached per device."""

import torch
from torchvision import datasets


MEAN, STD = 0.2860, 0.3530


def load_fashion_mnist_tensors(data_dir="./data", device="cpu", val_split=10_000, seed=0):
    """FashionMNIST train split as normalised tensors on `device`: a fixed train/val
    split (`seed`), so every run of every engine trains on the same D."""
    train = datasets.FashionMNIST(data_dir, train=True, download=True)
    X = ((train.data.float() / 255 - MEAN) / STD).unsqueeze(1)
    Y = train.targets
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    tr, va = perm[:len(X) - val_split], perm[len(X) - val_split:]
    return X[tr].to(device), Y[tr].to(device), X[va].to(device), Y[va].to(device)


class Data:
    """FashionMNIST tensors loaded once on the CPU; copies on other devices are cached."""

    def __init__(self, Xtr, Ytr, Xva, Yva):
        self.cpu = (Xtr, Ytr, Xva, Yva)
        self._on = {"cpu": self.cpu}

    @classmethod
    def fashion_mnist(cls):
        return cls(*load_fashion_mnist_tensors(device="cpu"))

    def on(self, dev):
        if dev not in self._on:
            self._on[dev] = tuple(t.to(dev) for t in self.cpu)
        return self._on[dev]

    @property
    def n(self):
        return len(self.cpu[0])
