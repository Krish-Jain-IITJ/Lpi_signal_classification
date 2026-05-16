# src/models/deep_learning/cnn2d.py
"""
2-D CNN classifier operating on STFT spectrograms [B, 1, F, T].

DRDO Deliverable: Goal 1 & 4 — spectrogram-based classification model.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from src.utils.logger import get_logger

log = get_logger(__name__)

try:
    import pytorch_lightning as pl
    _PL = True
except ImportError:
    pl = None; _PL = False


class CNN2DBackbone(nn.Module):
    """Four-block 2D-CNN feature extractor for spectrogram inputs."""

    def __init__(
        self,
        in_channels: int = 1,
        filters: Tuple[int, ...] = (32, 64, 128, 256),
        kernel_size: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        blocks = []
        ch = in_channels
        for f in filters:
            blocks.append(nn.Sequential(
                nn.Conv2d(ch, f, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            ch = f
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.out_features = filters[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.pool(self.blocks(x)).squeeze(-1).squeeze(-1))


if _PL:
    class CNN2DClassifier(pl.LightningModule):
        """2-D CNN classifier for spectrogram inputs."""

        def __init__(
            self,
            in_channels: int = 1,
            filters: Tuple[int, ...] = (32, 64, 128, 256),
            kernel_size: int = 3,
            dropout: float = 0.3,
            fc_hidden: int = 512,
            n_classes: int = 5,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
        ) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.backbone = CNN2DBackbone(in_channels, filters, kernel_size, dropout)
            self.head = nn.Sequential(
                nn.Linear(self.backbone.out_features, fc_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fc_hidden, n_classes),
            )
            self.loss_fn = nn.CrossEntropyLoss()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.backbone(x))

        def _step(self, batch: Dict, stage: str) -> torch.Tensor:
            logits = self(batch["spectrogram"])
            loss = self.loss_fn(logits, batch["label"])
            acc = (logits.argmax(-1) == batch["label"]).float().mean()
            self.log(f"{stage}_loss", loss, prog_bar=True)
            self.log(f"{stage}_acc", acc, prog_bar=True)
            return loss

        def training_step(self, batch, batch_idx): return self._step(batch, "train")
        def validation_step(self, batch, batch_idx): self._step(batch, "val")
        def test_step(self, batch, batch_idx): self._step(batch, "test")

        def configure_optimizers(self):
            opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
            return opt


if __name__ == "__main__":
    B = 4
    x = torch.randn(B, 1, 129, 64)
    bb = CNN2DBackbone()
    assert bb(x).shape == (B, 256)
    if _PL:
        m = CNN2DClassifier()
        assert m(x).shape == (B, 5)
    print("cnn2d.py self-test: OK")
