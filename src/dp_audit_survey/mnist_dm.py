import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import lightning as L

from dp_audit_survey.sampling import PoissonBatchSampler

MEAN, STD = 0.2860, 0.3530


class FashionMNISTDataModule(L.LightningDataModule):
    """batch_size is the EXPECTED batch size; q = batch_size / n_train.
    sampler: "poisson" (matches the accountant) or "shuffle" (bug variant)."""

    def __init__(
        self, data_dir: str = "./data", batch_size: int = 256,
        val_split: int = 10_000, num_workers: int = 0,
        sampler: str = "poisson", seed: int = 0,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_split = val_split
        self.num_workers = num_workers
        self.sampler = sampler
        self.seed = seed
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((MEAN,), (STD,)),
        ])

    def prepare_data(self):
        datasets.FashionMNIST(self.data_dir, train=True, download=True)
        datasets.FashionMNIST(self.data_dir, train=False, download=True)

    def setup(self, stage: str | None = None):
        if stage in ("fit", "validate", None):
            full_train = datasets.FashionMNIST(
                self.data_dir, train=True, transform=self.transform
            )
            train_size = len(full_train) - self.val_split
            self.train_dataset, self.val_dataset = random_split(
                full_train, [train_size, self.val_split],
                generator=torch.Generator().manual_seed(self.seed),   # same split every run
            )
        if stage in ("test", "predict", None):
            self.test_dataset = datasets.FashionMNIST(
                self.data_dir, train=False, transform=self.transform
            )

    @property
    def n_train(self):
        return len(self.train_dataset)

    @property
    def q(self):
        return self.batch_size / self.n_train

    @property
    def steps_per_epoch(self):
        return round(1 / self.q)

    def train_dataloader(self):
        if self.sampler == "poisson":
            bs = PoissonBatchSampler(self.n_train, self.q, self.steps_per_epoch, seed=self.seed)
            return DataLoader(self.train_dataset, batch_sampler=bs, num_workers=self.num_workers)
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
                          drop_last=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=1024, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=1024, num_workers=self.num_workers)


def load_fashion_mnist_tensors(data_dir="./data", device="cpu", val_split=10_000, seed=0):
    """Whole dataset as normalised tensors on `device`, with the same split as the
    DataModule. Use with dp_sgd.train_dpsgd for fast multi-run audits."""
    train = datasets.FashionMNIST(data_dir, train=True, download=True)
    X = ((train.data.float() / 255 - MEAN) / STD).unsqueeze(1)
    Y = train.targets
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    tr, va = perm[:len(X) - val_split], perm[len(X) - val_split:]
    return X[tr].to(device), Y[tr].to(device), X[va].to(device), Y[va].to(device)
