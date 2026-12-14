from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import lightning as L


class FashionMNISTDataModule(L.LightningDataModule):
    def __init__(
        self, data_dir: str = "./data", batch_size: int = 64, 
        val_split: int = 10_000, num_workers: int = 0,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_split = val_split
        self.num_workers = num_workers
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])

    def prepare_data(self):
        datasets.FashionMNIST(self.data_dir, train=True, download=True)
        datasets.FashionMNIST(self.data_dir, train=False, download=True)

    def setup(self, stage: str | None = None):
        if stage in ("fit", None):
            full_train = datasets.FashionMNIST(
                self.data_dir, train=True, transform=self.transform
            )
            train_size = len(full_train) - self.val_split
            self.train_dataset, self.val_dataset = random_split(
                full_train, [train_size, self.val_split]
            )
        if stage in ("test", "predict", None):
            self.test_dataset = datasets.FashionMNIST(
                self.data_dir, train=False, transform=self.transform
            )

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers)