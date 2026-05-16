# src/models/deep_learning/hybrid_cnn_lstm.py
"""
Hybrid CNN-LSTM model for LPI classification.

Architecture:  CNN1D stem → BiLSTM → classification head.
The CNN extracts local features; the LSTM models temporal dynamics.

DRDO Deliverable: Goal 1 & 4 — hybrid architecture comparison study.

Inputs:  IQ tensor [B, 2, N]
Outputs: class logits [B, 5]
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from src.utils.logger import get_logger

log = get_logger(__name__)

try:
    import pytorch_lightning as pl
    _PL = True
except ImportError:
    pl = None; _PL = False


class HybridCNNLSTM(nn.Module if not _PL else pl.LightningModule):
    """CNN feature extractor followed by a BiLSTM sequence model.

    Parameters
    ----------
    in_channels: Input channels (2 for IQ).
    cnn_filters: Filter counts for each CNN block.
    cnn_kernels: Kernel sizes for each CNN block.
    lstm_hidden: BiLSTM hidden size per direction.
    lstm_layers: Number of stacked LSTM layers.
    dropout:     Dropout rate.
    n_classes:   Output class count.
    """

    def __init__(
        self,
        in_channels: int = 2,
        cnn_filters: List[int] = None,
        cnn_kernels: List[int] = None,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.3,
        n_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        if _PL:
            self.save_hyperparameters()
        if cnn_filters is None:
            cnn_filters = [64, 128, 256]
        if cnn_kernels is None:
            cnn_kernels = [7, 5, 3]

        # ── CNN stem ──────────────────────────────────────────────────── #
        cnn_blocks = []
        ch = in_channels
        for f, k in zip(cnn_filters, cnn_kernels):
            cnn_blocks.append(nn.Sequential(
                nn.Conv1d(ch, f, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(f),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            ))
            ch = f
        self.cnn = nn.Sequential(*cnn_blocks)

        # ── BiLSTM ────────────────────────────────────────────────────── #
        self.lstm = nn.LSTM(
            input_size=ch,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out = lstm_hidden * 2   # bidirectional

        # ── Head ──────────────────────────────────────────────────────── #
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out, n_classes),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, N]
        x = self.cnn(x)                     # [B, C, T']
        x = x.transpose(1, 2)              # [B, T', C]
        _, (hn, _) = self.lstm(x)
        feat = torch.cat([hn[-2], hn[-1]], dim=-1)   # last layer, both dirs
        return self.head(feat)

    if _PL:
        def _step(self, batch: Dict, stage: str) -> torch.Tensor:
            logits = self(batch["iq"])
            loss = self.loss_fn(logits, batch["label"])
            acc = (logits.argmax(-1) == batch["label"]).float().mean()
            self.log(f"{stage}_loss", loss, prog_bar=True)
            self.log(f"{stage}_acc", acc, prog_bar=True)
            return loss

        def training_step(self, batch, batch_idx): return self._step(batch, "train")
        def validation_step(self, batch, batch_idx): self._step(batch, "val")
        def test_step(self, batch, batch_idx): self._step(batch, "test")

        def configure_optimizers(self):
            opt = torch.optim.AdamW(
                self.parameters(), lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
            return opt


if __name__ == "__main__":
    B, N = 4, 512
    x = torch.randn(B, 2, N)
    m = HybridCNNLSTM(cnn_filters=[32, 64], cnn_kernels=[7, 5], n_classes=5)
    out = m(x)
    assert out.shape == (B, 5)
    log.info("HybridCNNLSTM output: %s", out.shape)
    print("hybrid_cnn_lstm.py self-test: OK")
