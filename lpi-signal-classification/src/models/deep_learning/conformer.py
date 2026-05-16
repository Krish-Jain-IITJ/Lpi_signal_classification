# src/models/deep_learning/conformer.py
"""
Dual-branch Conformer for LPI signal classification.

Architecture
------------
Branch A — IQ stream:
    Conv1D stem → N × ConformerBlock (multi-head attention + convolution module)

Branch B — Spectrogram stream:
    Lightweight 2D-CNN → flatten → Linear projection

Fusion:
    Concatenate both branch embeddings → MLP head → class logits [B, 5]
    Optional regression sub-head → hop_rate prediction [B, 1]

The Conformer (Gulati et al., 2020) uses a sandwich structure:
    FF/2 → MHSA → Conv → FF/2
which captures both global context (attention) and local patterns
(depthwise convolution) simultaneously — ideal for FH signals.

DRDO Deliverable: Goal 1 & 4 — primary classification model (≥ 90% acc).

Reference: Gulati et al. (2020). Conformer: Convolution-augmented Transformer
    for Speech Recognition. Interspeech 2020.

Inputs:  iq [B, 2, N] + spectrogram [B, 1, F, T]
Outputs: class logits [B, 5],  hop_rate [B, 1]  (multitask head)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logger import get_logger

log = get_logger(__name__)

try:
    import pytorch_lightning as pl
    _PL = True
except ImportError:
    pl = None; _PL = False


# ─────────────────────────────────────────────────────────────────────────── #
# Building blocks
# ─────────────────────────────────────────────────────────────────────────── #

class FeedForwardModule(nn.Module):
    """Conformer feed-forward module with pre-norm (LayerNorm)."""

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.ff(self.norm(x))


class MultiHeadSelfAttentionModule(nn.Module):
    """Conformer MHSA module with relative positional encoding (simplified)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        out, _ = self.attn(normed, normed, normed)
        return x + self.dropout(out)


class ConvolutionModule(nn.Module):
    """Conformer pointwise–depthwise–pointwise convolution module."""

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)          # gated linear unit
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model, bias=False,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        residual = x
        x = self.norm(x).transpose(1, 2)          # [B, d_model, T]
        x = self.pw1(x)                            # [B, 2*d, T]
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * torch.sigmoid(x2)                # GLU
        x = self.dw(x)
        x = self.bn(x)
        x = F.silu(x)
        x = self.pw2(x).transpose(1, 2)           # [B, T, d_model]
        return residual + self.dropout(x)


class ConformerBlock(nn.Module):
    """Full Conformer encoder block: FF → MHSA → Conv → FF."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        conv_kernel_size: int = 31,
        ff_expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ff1 = FeedForwardModule(d_model, ff_expansion, dropout)
        self.attn = MultiHeadSelfAttentionModule(d_model, nhead, dropout)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ff2 = FeedForwardModule(d_model, ff_expansion, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ff1(x)
        x = self.attn(x)
        x = self.conv(x)
        x = self.ff2(x)
        return self.norm(x)


# ─────────────────────────────────────────────────────────────────────────── #
# Branch A: IQ Conformer
# ─────────────────────────────────────────────────────────────────────────── #

class IQConformerBranch(nn.Module):
    """Conv1D stem + Conformer encoder for raw IQ input.

    Stem downsamples by 4× via two MaxPool1d(2) layers.
    Output: [B, d_model] (global average pooled).
    """

    def __init__(
        self,
        in_channels: int = 2,
        stem_filters: int = 64,
        stem_kernel: int = 7,
        d_model: int = 256,
        n_blocks: int = 4,
        nhead: int = 4,
        conv_kernel_size: int = 31,
        ff_expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Increased downsampling for 100k samples: 2x2x2x2x2x2 = 64x
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_filters, stem_kernel, stride=2, padding=stem_kernel // 2, bias=False),
            nn.BatchNorm1d(stem_filters),
            nn.ReLU(inplace=True),
            nn.Conv1d(stem_filters, stem_filters, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(stem_filters),
            nn.ReLU(inplace=True),
            nn.Conv1d(stem_filters, stem_filters, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(stem_filters),
            nn.ReLU(inplace=True),
            nn.Conv1d(stem_filters, d_model, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2), # 16x -> 32x
            nn.MaxPool1d(2), # 32x -> 64x
        )
        self.conformer = nn.Sequential(*[
            ConformerBlock(d_model, nhead, conv_kernel_size, ff_expansion, dropout)
            for _ in range(n_blocks)
        ])
        self.out_features = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, N]  (N=100,000)
        x = self.stem(x)                        # [B, d_model, N/64] (N/64 ≈ 1562)
        x = x.transpose(1, 2)                   # [B, N/64, d_model]
        x = self.conformer(x)                   # [B, N/64, d_model]
        return x.mean(dim=1)                    # [B, d_model]



# ─────────────────────────────────────────────────────────────────────────── #
# Branch B: Spectrogram CNN
# ─────────────────────────────────────────────────────────────────────────── #

class SpectrogramCNNBranch(nn.Module):
    """Lightweight 2D-CNN encoder for STFT spectrograms.

    Output: [B, d_model] (global average pooled).
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_filters: int = 32,
        n_layers: int = 3,
        d_model: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers = []
        ch = in_channels
        for i in range(n_layers):
            f = base_filters * (2 ** i)
            layers += [
                nn.Conv2d(ch, f, 3, padding=1, bias=False),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            ch = f
        self.cnn = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, d_model),
            nn.Dropout(dropout),
        )
        self.out_features = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.cnn(x))           # [B, d_model]


# ─────────────────────────────────────────────────────────────────────────── #
# Full Conformer
# ─────────────────────────────────────────────────────────────────────────── #

class ConformerLPI(nn.Module if not _PL else pl.LightningModule):
    """Dual-branch Conformer for LPI signal classification + hop rate regression.

    Parameters
    ----------
    See module docstring.  All architectural hyper-parameters are exposed.
    lr, weight_decay: Lightning optimiser params.
    alpha, beta: classification and regression loss weights.
    """

    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

    def __init__(
        self,
        # IQ branch
        iq_in_channels: int = 2,
        iq_stem_filters: int = 64,
        iq_stem_kernel: int = 7,
        n_conformer_blocks: int = 4,
        d_model: int = 256,
        nhead: int = 4,
        conv_kernel_size: int = 31,
        ff_expansion: int = 4,
        dropout: float = 0.1,
        # Spectrogram branch
        spec_in_channels: int = 1,
        spec_base_filters: int = 32,
        spec_n_layers: int = 3,
        # Fusion + heads
        fusion_hidden: int = 256,
        n_classes: int = 5,
        # Lightning
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        alpha: float = 1.0,
        beta: float = 0.5,
    ) -> None:
        super().__init__()
        if _PL:
            self.save_hyperparameters()

        self.iq_branch = IQConformerBranch(
            iq_in_channels, iq_stem_filters, iq_stem_kernel,
            d_model, n_conformer_blocks, nhead, conv_kernel_size,
            ff_expansion, dropout,
        )
        self.spec_branch = SpectrogramCNNBranch(
            spec_in_channels, spec_base_filters, spec_n_layers, d_model, dropout
        )

        fused_dim = d_model * 2
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(fusion_hidden, n_classes)
        self.reg_head = nn.Sequential(
            nn.Linear(fusion_hidden, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.alpha = alpha
        self.beta = beta
        self.ce_loss = nn.CrossEntropyLoss()
        self.huber = nn.HuberLoss(delta=1.0)

    def forward(
        self,
        iq: torch.Tensor,
        spec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        iq   : [B, 2, N]
        spec : [B, 1, F, T] — if None, zero tensor is used.

        Returns
        -------
        logits    : [B, n_classes]
        hop_pred  : [B, 1]  (log-scaled hop rate prediction)
        """
        iq_feat = self.iq_branch(iq)
        if spec is None:
            spec = torch.zeros(iq.size(0), 1, 129, 64, device=iq.device)
        spec_feat = self.spec_branch(spec)
        fused = self.fusion(torch.cat([iq_feat, spec_feat], dim=-1))
        logits = self.cls_head(fused)
        hop_pred = self.reg_head(fused)
        return logits, hop_pred

    def predict(self, iq: torch.Tensor, spec: Optional[torch.Tensor] = None) -> Dict:
        """Inference helper; returns class names + confidence + hop rate estimate."""
        self.eval()
        with torch.no_grad():
            logits, hop_pred = self(iq, spec)
            probs = torch.softmax(logits, dim=-1)
            cls_ids = probs.argmax(-1)
        return {
            "class_id": cls_ids.cpu().numpy(),
            "class_name": [self.CLASS_NAMES[i] for i in cls_ids.cpu().tolist()],
            "confidence": probs.max(-1).values.cpu().numpy(),
            "probs": probs.cpu().numpy(),
            "hop_rate_pred": hop_pred.squeeze(-1).cpu().numpy(),
        }

    # ── Lightning ────────────────────────────────────────────────────── #
    if _PL:
        def _step(self, batch: Dict, stage: str) -> torch.Tensor:
            logits, hop_pred = self(
                batch["iq"],
                batch.get("spectrogram"),
            )
            cls_loss = self.ce_loss(logits, batch["label"])
            hop_loss = self.huber(
                hop_pred.squeeze(-1),
                torch.log1p(batch["hop_rate"].float()),
            )
            loss = self.alpha * cls_loss + self.beta * hop_loss
            acc = (logits.argmax(-1) == batch["label"]).float().mean()
            self.log_dict({
                f"{stage}_loss": loss,
                f"{stage}_cls_loss": cls_loss,
                f"{stage}_hop_loss": hop_loss,
                f"{stage}_acc": acc,
            }, prog_bar=(stage == "val"))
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
                opt, T_0=10, T_mult=2, eta_min=1e-6
            )
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "epoch",
                                     "monitor": "val_loss"}}


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, N = 2, 2048
    iq = torch.randn(B, 2, N)
    spec = torch.randn(B, 1, 129, 64)

    model = ConformerLPI(d_model=64, n_conformer_blocks=2, nhead=4,
                         spec_base_filters=16, spec_n_layers=2, fusion_hidden=64)
    logits, hop = model(iq, spec)
    log.info("logits=%s  hop=%s", logits.shape, hop.shape)
    assert logits.shape == (B, 5)
    assert hop.shape == (B, 1)

    result = model.predict(iq, spec)
    log.info("Predict: classes=%s  conf=%s", result["class_name"], result["confidence"].round(3))

    total = sum(p.numel() for p in model.parameters())
    log.info("Total parameters: %d (%.1f M)", total, total / 1e6)
    print("conformer.py self-test: OK")
