# src/models/deep_learning/resnet1d.py
"""
ResNet-18-style 1D residual network for IQ signal classification.

Purpose:
    Provides a residual learning backbone for raw IQ input, mitigating
    the vanishing gradient problem and enabling deeper feature learning
    compared to the plain CNN1D model.

DRDO Deliverable: Goal 1 & 4 — deep learning classification (models module).

Inputs:  IQ tensor [B, 2, N].
Outputs: class logits [B, 5]; feature embedding [B, 512] if ``return_features=True``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.utils.logger import get_logger

log = get_logger(__name__)


class _ResBlock1D(nn.Module):
    """Basic 1D residual block with optional downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.skip = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: Tensor) -> Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x), inplace=True)


class ResNet1DBackbone(nn.Module):
    """ResNet-18-style 1D backbone for raw IQ signals.

    Parameters
    ----------
    in_channels:
        Input channels (2 for IQ).
    base_filters:
        Base filter count (doubled at each stage).
    n_blocks:
        Number of residual blocks per stage (ResNet-18 uses [2,2,2,2]).
    dropout:
        Dropout probability before the classifier.
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_filters: int = 64,
        n_blocks: List[int] = (2, 2, 2, 2),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_filters, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        # Residual stages
        ch = base_filters
        stages = []
        for i, n in enumerate(n_blocks):
            out_ch = base_filters * (2 ** i)
            stride = 1 if i == 0 else 2
            stage = [_ResBlock1D(ch, out_ch, stride=stride)]
            for _ in range(n - 1):
                stage.append(_ResBlock1D(out_ch, out_ch))
            stages.append(nn.Sequential(*stage))
            ch = out_ch
        self.stages = nn.ModuleList(stages)

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.out_channels = ch

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.gap(x).squeeze(-1)
        return self.dropout(x)


class ResNet1DClassifier(nn.Module):
    """ResNet1D with classification head.

    Parameters
    ----------
    n_classes:
        Output class count.
    return_features:
        If *True*, ``forward`` returns ``(logits, features)``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_filters: int = 64,
        n_blocks: List[int] = (2, 2, 2, 2),
        dropout: float = 0.3,
        n_classes: int = 5,
        return_features: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = ResNet1DBackbone(in_channels, base_filters, n_blocks, dropout)
        self.head = nn.Linear(self.backbone.out_channels, n_classes)
        self.return_features = return_features

    def forward(self, x: Tensor) -> Tensor | Tuple[Tensor, Tensor]:
        feats = self.backbone(x)
        logits = self.head(feats)
        if self.return_features:
            return logits, feats
        return logits


try:
    import pytorch_lightning as pl
    from torchmetrics import Accuracy, F1Score

    class ResNet1DLightning(pl.LightningModule):
        """Lightning wrapper for ResNet1DClassifier."""

        def __init__(
            self,
            in_channels: int = 2,
            base_filters: int = 64,
            n_blocks=(2, 2, 2, 2),
            dropout: float = 0.3,
            n_classes: int = 5,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
        ) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.model = ResNet1DClassifier(
                in_channels, base_filters, list(n_blocks), dropout, n_classes
            )
            self.loss_fn = nn.CrossEntropyLoss()
            self.val_acc = Accuracy(task="multiclass", num_classes=n_classes)
            self.val_f1 = F1Score(task="multiclass", num_classes=n_classes, average="macro")

        def forward(self, iq: Tensor) -> Tensor:
            return self.model(iq)

        def training_step(self, batch: Dict[str, Tensor], _: int) -> Tensor:
            logits = self(batch["iq"])
            loss = self.loss_fn(logits, batch["label"])
            self.log("train_loss", loss, prog_bar=True)
            return loss

        def validation_step(self, batch: Dict[str, Tensor], _: int) -> None:
            logits = self(batch["iq"])
            loss = self.loss_fn(logits, batch["label"])
            preds = logits.argmax(-1)
            self.val_acc(preds, batch["label"])
            self.val_f1(preds, batch["label"])
            self.log_dict({"val_loss": loss, "val_acc": self.val_acc, "val_f1": self.val_f1}, prog_bar=True)

        def configure_optimizers(self):
            opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
            sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
            return {"optimizer": opt, "lr_scheduler": sch}

except ImportError:
    log.warning("pytorch_lightning not installed — ResNet1DLightning unavailable.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(42)
    B, N = 4, 100_000
    x = torch.randn(B, 2, N)

    model = ResNet1DClassifier(n_classes=5, return_features=True)
    model.eval()
    with torch.no_grad():
        logits, feats = model(x)
    log.info("ResNet1D logits: %s  features: %s", logits.shape, feats.shape)
    assert logits.shape == (B, 5)
    assert feats.shape[0] == B

    n_params = sum(p.numel() for p in model.parameters())
    log.info("ResNet1D parameters: %d (%.2f M)", n_params, n_params / 1e6)
    print("resnet1d.py self-test: OK")
