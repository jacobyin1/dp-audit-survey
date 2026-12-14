import lightning as L

from dp_audit_survey.dp_sgd import DPModule
from dp_audit_survey.mnist_dm import FashionMNISTDataModule


def main():
    trainer = L.Trainer(min_epochs=10)
    m = DPModule(lr=0.1, C=1, sigma=1)
    dm = FashionMNISTDataModule()
    trainer.fit(m, datamodule=dm)