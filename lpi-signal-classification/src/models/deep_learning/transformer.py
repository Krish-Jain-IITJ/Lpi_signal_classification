# src/models/deep_learning/transformer.py
"""
Vision-Transformer-inspired Signal Transformer for IQ classification.

Purpose:
    Treats raw IQ as a sequence of overlapping patches, projects each patch
    to a token embedding, and applies a standard Transformer encoder with
    a learnable [CLS] token for classification and average pooling for
    hop rate regression.

DRDO Deliverable: Goal 1 & 2 — advanced DL models (models module).

Reference:
    Dosovitskiy, A. et al. (2020). An Image is Worth 16x16 Words. ICLR 2021.

Inputs:  IQ tensor [B, 2, N].
Outputs: {"class_logits": [B, 5], "hop_rate_pred": [B, 1]}.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from src.utils.logger import get_logger

log = get_logger(__name__)


class SignalPatchEmbedding(nn.Module):
    """Split IQ signal into overlapping patches and linearly embed each.

    Parameters
    ----------
    in_channels:
        IQ channels (2).
    patch_size:
        Number of samples per patch.
    d_model:
        Embedding dimension.
    stride:
        Patch stride (< patch_size for overlap).
    """

    def __init__(
        self,
        in_channels: int = 2,
        patch_size: int = 128,
        d_model: int = 256,
        stride: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size // 2
        # Use Conv1d as efficient patch projection
        self.proj = nn.Conv1d(
            in_channels, d_model,
            kernel_size=patch_size, stride=self.stride,
            bias=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Embed IQ patches.

        Parameters
        ----------
        x:
            IQ tensor, shape ``[B, 2, N]``.

        Returns
        -------
        Tensor  shape ``[B, L, d_model]`` where L = number of patches.
        """
        x = self.proj(x)          # [B, d_model, L]
        x = x.permute(0, 2, 1)   # [B, L, d_model]
        return self.norm(x)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class SignalTransformerBackbone(nn.Module):
    """Transformer encoder backbone for IQ signal sequences.

    Parameters
    ----------
    in_channels, patch_size, d_model, nhead, num_encoder_layers,
    dim_feedforward, dropout, max_seq_len:
        Standard transformer / patching parameters.
    """

    def __init__(
        self,
        in_channels: int = 2,
        patch_size: int = 128,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.patch_embed = SignalPatchEmbedding(in_channels, patch_size, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_enc = PositionalEncoding(d_model, max_len=max_seq_len + 1, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,    # Pre-LN for stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.norm = nn.LayerNorm(d_model)

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            IQ tensor, shape ``[B, 2, N]``.

        Returns
        -------
        Tensor  shape ``[B, L+1, d_model]`` (CLS token is index 0).
        """
        B = x.shape[0]
        tokens = self.patch_embed(x)                         # [B, L, D]
        cls = self.cls_token.expand(B, -1, -1)               # [B, 1, D]
        tokens = torch.cat([cls, tokens], dim=1)             # [B, L+1, D]
        tokens = self.pos_enc(tokens)
        tokens = self.encoder(tokens)
        return self.norm(tokens)


class SignalTransformer(nn.Module):
    """Full Signal Transformer with classification and regression heads.

    Parameters
    ----------
    n_classes:
        Number of signal classes.
    All other args forwarded to :class:`SignalTransformerBackbone`.
    """

    def __init__(
        self,
        in_channels: int = 2,
        patch_size: int = 128,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 1024,
        n_classes: int = 5,
    ) -> None:
        super().__init__()
        self.backbone = SignalTransformerBackbone(
            in_channels, patch_size, d_model, nhead,
            num_encoder_layers, dim_feedforward, dropout, max_seq_len,
        )
        # CLS token → classification
        self.cls_head = nn.Linear(d_model, n_classes)
        # Avg pool over tokens → regression
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Softplus(),      # hop rate must be ≥ 0
        )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        tokens = self.backbone(x)           # [B, L+1, D]
        cls_feat = tokens[:, 0]             # [B, D]
        avg_feat = tokens[:, 1:].mean(1)    # [B, D]

        return {
            "class_logits": self.cls_head(cls_feat),   # [B, n_classes]
            "hop_rate_pred": self.reg_head(avg_feat),  # [B, 1]
        }


try:
    import pytorch_lightning as pl
    from torchmetrics import Accuracy, F1Score
    from src.training.loss_functions import MultitaskLoss

    class SignalTransformerLightning(pl.LightningModule):
        """Lightning wrapper for SignalTransformer."""

        def __init__(
            self,
            in_channels: int = 2,
            patch_size: int = 128,
            d_model: int = 256,
            nhead: int = 8,
            num_encoder_layers: int = 6,
            dim_feedforward: int = 512,
            dropout: float = 0.1,
            max_seq_len: int = 1024,
            n_classes: int = 5,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
            alpha: float = 1.0,
            beta: float = 0.5,
        ) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.model = SignalTransformer(
                in_channels, patch_size, d_model, nhead,
                num_encoder_layers, dim_feedforward, dropout, max_seq_len, n_classes,
            )
            self.loss_fn = MultitaskLoss(alpha=alpha, beta=beta)
            self.val_acc = Accuracy(task="multiclass", num_classes=n_classes)
            self.val_f1 = F1Score(task="multiclass", num_classes=n_classes, average="macro")

        def forward(self, iq: Tensor) -> Dict[str, Tensor]:
            return self.model(iq)

        def _step(self, batch: Dict[str, Tensor]):
            out = self(batch["iq"])
            total, lc, lr_ = self.loss_fn(
                out["class_logits"], batch["label"],
                out["hop_rate_pred"], batch["hop_rate"],
            )
            return total, lc, lr_, out["class_logits"].argmax(-1), batch["label"]

        def training_step(self, batch, _):
            total, lc, lr_, _, _ = self._step(batch)
            self.log_dict({"train_loss": total, "train_cls": lc, "train_reg": lr_}, prog_bar=True)
            return total

        def validation_step(self, batch, _):
            total, lc, lr_, preds, labels = self._step(batch)
            self.val_acc(preds, labels)
            self.val_f1(preds, labels)
            self.log_dict({"val_loss": total, "val_acc": self.val_acc, "val_f1": self.val_f1}, prog_bar=True)

        def configure_optimizers(self):
            opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
            sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
            return {"optimizer": opt, "lr_scheduler": sch}

except ImportError:
    log.warning("pytorch_lightning not installed — SignalTransformerLightning unavailable.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(42)
    B, N = 2, 4096   # small N for fast self-test
    x = torch.randn(B, 2, N)

    model = SignalTransformer(patch_size=64, d_model=64, nhead=4, num_encoder_layers=2, dim_feedforward=128)
    model.eval()
    with torch.no_grad():
        out = model(x)
    log.info("Transformer class_logits: %s  hop_rate_pred: %s", out["class_logits"].shape, out["hop_rate_pred"].shape)
    assert out["class_logits"].shape == (B, 5)
    assert out["hop_rate_pred"].shape == (B, 1)
    assert (out["hop_rate_pred"] >= 0).all(), "Hop rate must be non-negative"

    n_params = sum(p.numel() for p in model.parameters())
    log.info("Transformer parameters: %d (%.2f M)", n_params, n_params / 1e6)
    print("transformer.py self-test: OK")
