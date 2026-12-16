"""Batch samplers.

poisson_batches  : what the PLD accountant assumes. Each step includes every
                   example independently with probability q (batch size varies).
shuffled_batches : fixed-size batches from a fresh permutation each epoch.
                   Reporting the Poisson epsilon for this is the "shuffling
                   reported as Poisson" bug; keep it as a switch for the bug study.
"""
import torch


def poisson_batches(N, q, T, generator=None, device="cpu"):
    for _ in range(T):
        mask = torch.rand(N, generator=generator, device=device) < q
        yield mask.nonzero().squeeze(1)


def shuffled_batches(N, B, T, generator=None, device="cpu"):
    t = 0
    while t < T:
        perm = torch.randperm(N, generator=generator, device=device)
        for s in range(0, N - B + 1, B):          # drop the last partial batch
            if t == T:
                return
            yield perm[s:s + B]
            t += 1


class PoissonBatchSampler(torch.utils.data.Sampler):
    """Poisson sampling for a DataLoader (pass as `batch_sampler=`).
    One 'epoch' is `steps` batches. An empty batch would break collation; with an
    expected batch size of a few dozen or more its probability is negligible."""

    def __init__(self, n, q, steps, seed=0):
        self.n, self.q, self.steps = n, q, steps
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            mask = torch.rand(self.n, generator=self.generator) < self.q
            yield mask.nonzero().squeeze(1).tolist()
