# src/models/deep_learning/cnn1d.py
"""
1D CNN classifier for raw IQ signal classification.

Purpose:
    A 4-block 1D convolutional neural network operating directly on raw IQ
    samples (2-channel: real + imaginary).  Serves as the lightest DL
    baseline, optimised for low-latency inference (< 20 ms target).

DRDO Deliverable: Goal 1 & 4 — deep learning classification (models module).

Inputs:  IQ tensor [B, 2, N].
Outputs: class logits [B, 5].
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.utils.logger import get_logger

log = get_logger(__name__)


class _ConvBlock(nn.Module):
    """Conv1d → BatchNorm → ReLU → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, pool: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CNN1DModel(nn.Module):
    """Raw IQ 1D-CNN classification backbone.

    Parameters
    ----------
    in_channels:
        Input channels (2 for IQ).
    filters:
        Filter counts per conv block.
    kernel_sizes:
        Kernel sizes per conv block.
    pool_size:
        Max-pool stride.
    dropout:
        Dropout probability after global average pooling.
    fc_hidden:
        Fully-connected hidden size.
    n_classes:
        Number of output classes.
    """

    def __init__(
        self,
        in_channels: int = 2,
        filters=(32, 64, 128, 256),
        kernel_sizes=(7, 5, 3, 3),
        pool_size: int = 2,
        dropout: float = 0.3,
        fc_hidden: int = 256,
        n_classes: int = 5,
    ) -> None:
        super().__init__()
        blocks = []
        ch = in_channels
        for f, k in zip(filters, kernel_sizes):
            blocks.append(_ConvBlock(ch, f, k, pool_size))
            ch = f
        self.conv_blocks = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_blocks(x)
        x = self.gap(x)
        return self.classifier(x)


try:
    import pytorch_lightning as pl
    from torchmetrics import Accuracy, F1Score

    class CNN1DClassifier(pl.LightningModule):
        """PyTorch Lightning wrapper for CNN1DModel.

        Parameters
        ----------
        lr:
            Learning rate.
        weight_decay:
            AdamW weight decay.
        All other kwargs forwarded to CNN1DModel.
        """

        def __init__(
            self,
            in_channels: int = 2,
            filters=(32, 64, 128, 256),
            kernel_sizes=(7, 5, 3, 3),
            pool_size: int = 2,
            dropout: float = 0.3,
            fc_hidden: int = 256,
            n_classes: int = 5,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
        ) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.model = CNN1DModel(
                in_channels, filters, kernel_sizes, pool_size,
                dropout, fc_hidden, n_classes,
            )
            self.loss_fn = nn.CrossEntropyLoss()
            self.train_acc = Accuracy(task="multiclass", num_classes=n_classes)
            self.val_acc = Accuracy(task="multiclass", num_classes=n_classes)
            self.val_f1 = F1Score(task="multiclass", num_classes=n_classes, average="macro")

        def forward(self, iq: Tensor) -> Tensor:
            return self.model(iq)

        def _shared_step(self, batch: Dict[str, Tensor]) -> tuple:
            logits = self(batch["iq"])
            labels = batch["label"]
            loss = self.loss_fn(logits, labels)
            preds = logits.argmax(dim=-1)
            return loss, preds, labels

        def training_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Tensor:
            loss, preds, labels = self._shared_step(batch)
            self.train_acc(preds, labels)
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
            self.log("train_acc", self.train_acc, on_epoch=True)
            return loss

        def validation_step(self, batch: Dict[str, Tensor], batch_idx: int) -> None:
            loss, preds, labels = self._shared_step(batch)
            self.val_acc(preds, labels)
            self.val_f1(preds, labels)
            self.log("val_loss", loss, prog_bar=True)
            self.log("val_acc", self.val_acc, prog_bar=True)
            self.log("val_f1", self.val_f1, prog_bar=True)

        def configure_optimizers(self):
            opt = torch.optim.AdamW(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
            sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
            return {"optimizer": opt, "lr_scheduler": sch}

except ImportError:
    log.warning("pytorch_lightning not installed — CNN1DClassifier Lightning wrapper unavailable.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(42)
    B, N = 8, 100_000
    x = torch.randn(B, 2, N)

    model = CNN1DModel()
    model.eval()
    with torch.no_grad():
        out = model(x)
    log.info("CNN1D output shape: %s", out.shape)
    assert out.shape == (B, 5), f"Expected (8, 5), got {out.shape}"

    n_params = sum(p.numel() for p in model.parameters())
    log.info("CNN1D parameters: %d (%.2f M)", n_params, n_params / 1e6)
    print("cnn1d.py self-test: OK")
CNN1DBackbone = CNN1DModel
