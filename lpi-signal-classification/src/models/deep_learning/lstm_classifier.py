# src/models/deep_learning/lstm_classifier.py
"""
Bidirectional LSTM classifier for LPI signal classification.

Purpose:
    Treats the IQ signal as a time series of [I, Q] pairs and passes it
    through a stacked BiLSTM.  Complementary to the CNN approaches since
    it captures long-range temporal patterns (e.g. burst inter-arrival
    structure) that local convolutions may miss.

DRDO Deliverable: Goal 1 & 4 — sequence model for LPI classification.

Inputs:  IQ tensor [B, 2, N]  (transposed to [B, N//stride, 2*stride] patches)
Outputs: class logits [B, 5]
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.utils.logger import get_logger

log = get_logger(__name__)

try:
    import pytorch_lightning as pl
    _PL = True
except ImportError:
    pl = None; _PL = False


class LSTMClassifier(nn.Module if not _PL else pl.LightningModule):
    """Stacked Bidirectional LSTM for LPI signal classification.

    The IQ signal [B, 2, N] is first patchified into non-overlapping frames
    of length *patch_size*, giving a sequence of shape [B, T, 2*patch_size].
    The LSTM then processes this sequence and the final hidden state is
    forwarded through a classification head.

    Parameters
    ----------
    in_channels:  Number of IQ channels (always 2).
    patch_size:   Samples per frame fed to LSTM as a single time step.
    hidden_size:  LSTM hidden units per direction.
    num_layers:   Number of stacked LSTM layers.
    bidirectional: Use BiLSTM (doubles effective hidden dim).
    dropout:      Dropout rate (applied between LSTM layers & before head).
    n_classes:    Output class count.
    lr, weight_decay: Optimizer hyper-parameters (Lightning only).
    """

    def __init__(
        self,
        in_channels: int = 2,
        patch_size: int = 128,
        hidden_size: int = 256,
        num_layers: int = 3,
        bidirectional: bool = True,
        dropout: float = 0.3,
        n_classes: int = 5,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        if _PL:
            self.save_hyperparameters()
        self.patch_size = patch_size
        input_size = in_channels * patch_size
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out, n_classes),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 2, N] → [B, T, 2*patch_size]"""
        B, C, N = x.shape
        ps = self.patch_size
        n_patches = N // ps
        x = x[:, :, : n_patches * ps]          # trim tail
        x = x.reshape(B, C, n_patches, ps)     # [B, 2, T, ps]
        x = x.permute(0, 2, 1, 3)              # [B, T, 2, ps]
        return x.reshape(B, n_patches, C * ps)  # [B, T, 2*ps]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self._patchify(x)
        _, (hn, _) = self.lstm(seq)
        # hn: [num_layers * num_directions, B, hidden]
        # Take last layer, both directions → concat
        if self.lstm.bidirectional:
            feat = torch.cat([hn[-2], hn[-1]], dim=-1)
        else:
            feat = hn[-1]
        return self.head(feat)

    # ── Lightning mixin ──────────────────────────────────────────────── #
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
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2
            )
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, N = 4, 1024
    x = torch.randn(B, 2, N)
    model = LSTMClassifier(patch_size=64, n_classes=5)
    logits = model(x)
    log.info("LSTM logits: %s", logits.shape)
    assert logits.shape == (B, 5)
    params = sum(p.numel() for p in model.parameters())
    log.info("Parameters: %d", params)
    print("lstm_classifier.py self-test: OK")
