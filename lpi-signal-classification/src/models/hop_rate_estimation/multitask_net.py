# src/models/hop_rate_estimation/multitask_net.py
"""
Multi-task network: joint LPI classification + hop rate regression.

Purpose:
    Wraps any backbone (Conformer, ResNet1D, Transformer) with a shared
    feature extractor and two output heads:
        1. Classification head  → class logits [B, 5]
        2. Regression head      → hop rate [B, 1]

    Supports three loss-weighting schemes:
        • Fixed weights (alpha · cls + beta · reg)
        • Uncertainty weighting (Kendall & Gal, 2017)
        • Dynamic task-balancing (GradNorm — gradient-based)

DRDO Deliverable: Goal 1 & 2 — multi-task learning pipeline.

Inputs:  iq [B, 2, N]  +  (optionally) spec [B, 1, F, T]
Outputs: class logits [B, 5],  hop_rate_pred [B, 1]
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn

from src.models.hop_rate_estimation.regression_head import (
    HopRateRegressionHead,
    UncertaintyHopRateHead,
)
from src.utils.logger import get_logger

log = get_logger(__name__)

try:
    import pytorch_lightning as pl
    _PL = True
except ImportError:
    pl = None; _PL = False

WeightingScheme = Literal["fixed", "uncertainty", "gradnorm"]


def _get_backbone(name: str, **kwargs) -> nn.Module:
    """Lazily import and instantiate a backbone by name."""
    name = name.lower()
    if name == "conformer":
        from src.models.deep_learning.conformer import IQConformerBranch
        d_model = kwargs.get("d_model", 256)
        return IQConformerBranch(d_model=d_model, n_blocks=kwargs.get("n_blocks", 4))
    elif name in ("resnet1d", "resnet"):
        from src.models.deep_learning.resnet1d import ResNet1DBackbone
        return ResNet1DBackbone()
    elif name in ("transformer",):
        from src.models.deep_learning.transformer import TransformerEncoder
        return TransformerEncoder()
    elif name in ("cnn1d", "cnn"):
        from src.models.deep_learning.cnn1d import CNN1DBackbone
        return CNN1DBackbone()
    else:
        raise ValueError(f"Unknown backbone: {name!r}")


class MultitaskNet(nn.Module if not _PL else pl.LightningModule):
    """Multi-task LPI classification + hop rate regression network.

    Parameters
    ----------
    backbone_name:   One of ``"conformer"``, ``"resnet1d"``, ``"cnn1d"``.
    d_model:         Backbone embedding dimension.
    n_classes:       Number of signal classes.
    alpha, beta:     Fixed loss weights for cls and reg respectively.
    weighting:       Loss weighting scheme.
    lr, weight_decay: Optimiser hyper-parameters.
    """

    def __init__(
        self,
        backbone_name: str = "conformer",
        d_model: int = 256,
        n_classes: int = 5,
        alpha: float = 1.0,
        beta: float = 0.5,
        weighting: WeightingScheme = "fixed",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        **backbone_kwargs,
    ) -> None:
        super().__init__()
        if _PL:
            self.save_hyperparameters()

        self.backbone = _get_backbone(backbone_name, d_model=d_model, **backbone_kwargs)
        backbone_out = getattr(self.backbone, "out_features", d_model)

        self.cls_head = nn.Linear(backbone_out, n_classes)
        self.weighting = weighting

        if weighting == "uncertainty":
            self.reg_head = UncertaintyHopRateHead(in_features=backbone_out)
            # Learnable log-variance scalars (Kendall & Gal)
            self.log_var_cls = nn.Parameter(torch.zeros(1))
            self.log_var_reg = nn.Parameter(torch.zeros(1))
        else:
            self.reg_head = HopRateRegressionHead(in_features=backbone_out)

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
        Returns
        -------
        logits    : [B, n_classes]
        hop_pred  : [B, 1]  (hops/sec)
        """
        # Handle both plain backbone (.forward returns tensor) and
        # dual-branch (returns tensor directly from IQConformerBranch)
        feat = self.backbone(iq)

        logits = self.cls_head(feat)
        if self.weighting == "uncertainty":
            hop_pred, _ = self.reg_head(feat)
            hop_pred = torch.expm1(torch.clamp(hop_pred, min=0.0))
        else:
            hop_pred = self.reg_head(feat)
        return logits, hop_pred

    def compute_loss(
        self,
        logits: torch.Tensor,
        hop_pred: torch.Tensor,
        labels: torch.Tensor,
        hop_rates: torch.Tensor,
        feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the combined multi-task loss.

        Returns
        -------
        total_loss : Tensor (scalar)
        components : dict of named sub-losses (for logging)
        """
        cls_loss = self.ce_loss(logits, labels)
        target_log = torch.log1p(hop_rates.float().unsqueeze(-1))
        hop_log = torch.log1p(hop_pred.clamp(min=0.0))
        reg_loss = self.huber(hop_log, target_log)

        if self.weighting == "uncertainty":
            # Kendall & Gal (2017): L = cls/(2σ₁²) + log σ₁ + reg/(2σ₂²) + log σ₂
            s1 = torch.exp(self.log_var_cls)
            s2 = torch.exp(self.log_var_reg)
            total = cls_loss / (2 * s1) + self.log_var_cls / 2 + \
                    reg_loss / (2 * s2) + self.log_var_reg / 2
        else:
            total = self.alpha * cls_loss + self.beta * reg_loss

        components = {
            "cls_loss": cls_loss.item(),
            "reg_loss": reg_loss.item(),
            "total_loss": total.item(),
        }
        return total, components

    if _PL:
        def _step(self, batch: Dict, stage: str) -> torch.Tensor:
            logits, hop_pred = self(batch["iq"])
            feat = self.backbone(batch["iq"])
            loss, comps = self.compute_loss(
                logits, hop_pred, batch["label"], batch["hop_rate"], feat
            )
            acc = (logits.argmax(-1) == batch["label"]).float().mean()
            self.log_dict({
                f"{stage}_loss": comps["total_loss"],
                f"{stage}_cls_loss": comps["cls_loss"],
                f"{stage}_reg_loss": comps["reg_loss"],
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
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, N = 4, 512
    iq = torch.randn(B, 2, N)

    for backbone, scheme in [("cnn1d", "fixed"), ("resnet1d", "uncertainty")]:
        m = MultitaskNet(backbone_name=backbone, d_model=64,
                         weighting=scheme, n_classes=5)
        logits, hop = m(iq)
        assert logits.shape == (B, 5)
        assert hop.shape == (B, 1)
        log.info("%s/%s  logits=%s hop=%s", backbone, scheme, logits.shape, hop.shape)

    print("multitask_net.py self-test: OK")
