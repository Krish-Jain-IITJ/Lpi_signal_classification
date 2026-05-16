# src/training/loss_functions.py
"""
Custom loss functions for LPI signal classification and hop rate estimation.

Purpose:
    Implements FocalLoss for handling class imbalance in classification,
    HuberLoss wrapper for hop rate regression, and MultitaskLoss combining
    both objectives with optional uncertainty-based weighting (Kendall et al.).

DRDO Deliverable: Goal 1 & 2 — training pipeline (training module).

Reference:
    Lin, T.Y. et al. (2017). Focal Loss for Dense Object Detection. ICCV.
    Kendall, A. et al. (2018). Multi-Task Learning Using Uncertainty to
    Weigh Losses for Scene Geometry and Semantics. CVPR.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.utils.logger import get_logger

log = get_logger(__name__)


class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification.

    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    Parameters
    ----------
    gamma:
        Focusing parameter (γ=0 → cross-entropy; γ>0 down-weights easy examples).
    alpha:
        Class weights tensor of shape ``[n_classes,]`` or *None* for uniform.
    reduction:
        ``"mean"`` (default), ``"sum"``, or ``"none"`` (per-sample loss).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None  # type: ignore[assignment]

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute focal loss.

        Parameters
        ----------
        logits:
            Raw (un-normalised) class scores, shape ``[B, C]``.
        targets:
            Integer class indices, shape ``[B,]``.

        Returns
        -------
        Tensor  scalar loss (or per-sample if ``reduction="none"``).
        """
        log_probs = F.log_softmax(logits, dim=-1)         # [B, C]
        probs = torch.exp(log_probs)                       # [B, C]

        # Gather target probabilities
        log_p_t = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)   # [B,]
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)           # [B,]

        focal_weight = (1.0 - p_t) ** self.gamma
        loss = -focal_weight * log_p_t                     # [B,]

        # Apply class weights
        if self.alpha is not None:
            at = self.alpha.gather(0, targets)             # [B,]
            loss = at * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class HuberLoss(nn.Module):
    """Huber loss wrapper for hop rate regression.

    Behaves as L2 for small errors and L1 for large ones, providing
    robustness to outlier hop rate estimates.

    Parameters
    ----------
    delta:
        Transition point between L2 and L1 behaviour.
    reduction:
        ``"mean"`` (default), ``"sum"``, or ``"none"``.
    """

    def __init__(self, delta: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        self._loss = nn.HuberLoss(delta=delta, reduction=reduction)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Huber loss.

        Parameters
        ----------
        pred:
            Predicted hop rates, shape ``[B,]`` or ``[B, 1]``.
        target:
            Ground-truth hop rates, shape ``[B,]`` or ``[B, 1]``.

        Returns
        -------
        Tensor  scalar loss.
        """
        return self._loss(pred.squeeze(-1), target.squeeze(-1))


class MultitaskLoss(nn.Module):
    """Combined classification + regression loss for multitask training.

    Supports two modes:
    1. **Fixed weights**: ``L = alpha * L_cls + beta * L_reg``
    2. **Uncertainty weighting** (Kendall et al.):
       ``L = exp(-s1) * L_cls + s1 + exp(-s2) * L_reg + s2``
       where s1, s2 are learned log-variances.

    Parameters
    ----------
    alpha:
        Classification loss weight (fixed weighting mode).
    beta:
        Regression loss weight (fixed weighting mode).
    focal_gamma:
        Gamma for the internal FocalLoss.
    huber_delta:
        Delta for the internal HuberLoss.
    use_uncertainty_weighting:
        If *True* use Kendall et al. uncertainty weighting.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        focal_gamma: float = 2.0,
        huber_delta: float = 1.0,
        use_uncertainty_weighting: bool = False,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.use_uncertainty = use_uncertainty_weighting
        self.cls_loss = FocalLoss(gamma=focal_gamma)
        self.reg_loss = HuberLoss(delta=huber_delta)

        if use_uncertainty_weighting:
            # log(σ²) — learned uncertainty parameters
            self.log_var_cls = nn.Parameter(torch.zeros(1))
            self.log_var_reg = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        cls_logits: Tensor,
        cls_targets: Tensor,
        reg_pred: Tensor,
        reg_targets: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute combined loss.

        Parameters
        ----------
        cls_logits:   shape ``[B, n_classes]``
        cls_targets:  shape ``[B,]``  long
        reg_pred:     shape ``[B,]`` or ``[B, 1]``
        reg_targets:  shape ``[B,]`` or ``[B, 1]``

        Returns
        -------
        total_loss : Tensor  (scalar)
        l_cls      : Tensor  (scalar, detached)
        l_reg      : Tensor  (scalar, detached)
        """
        l_cls = self.cls_loss(cls_logits, cls_targets)
        l_reg = self.reg_loss(reg_pred, reg_targets)

        if self.use_uncertainty:
            precision_cls = torch.exp(-self.log_var_cls)
            precision_reg = torch.exp(-self.log_var_reg)
            total = (
                precision_cls * l_cls + self.log_var_cls
                + precision_reg * l_reg + self.log_var_reg
            )
        else:
            total = self.alpha * l_cls + self.beta * l_reg

        return total, l_cls.detach(), l_reg.detach()


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(42)
    B, C = 16, 5
    logits = torch.randn(B, C)
    targets = torch.randint(0, C, (B,))
    preds = torch.rand(B)
    gt = torch.rand(B) * 1000.0

    fl = FocalLoss(gamma=2.0)
    loss_fl = fl(logits, targets)
    log.info("FocalLoss: %.4f (finite=%s)", loss_fl.item(), loss_fl.isfinite().item())
    assert loss_fl.isfinite()

    hl = HuberLoss(delta=1.0)
    loss_hl = hl(preds, gt / 1000.0)
    log.info("HuberLoss: %.4f", loss_hl.item())
    assert loss_hl.isfinite()

    # Fixed weights
    mtl = MultitaskLoss(alpha=1.0, beta=0.5)
    total, lc, lr = mtl(logits, targets, preds, gt / 1000.0)
    log.info("MultitaskLoss: total=%.4f, cls=%.4f, reg=%.4f", total.item(), lc.item(), lr.item())
    assert total.isfinite()

    # Uncertainty weighting
    mtl_unc = MultitaskLoss(use_uncertainty_weighting=True)
    total_u, _, _ = mtl_unc(logits, targets, preds, gt / 1000.0)
    assert total_u.isfinite()

    print("loss_functions.py self-test: OK")
