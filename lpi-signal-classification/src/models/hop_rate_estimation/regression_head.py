# src/models/hop_rate_estimation/regression_head.py
"""
Hop rate regression head for attachment to any backbone.

Purpose:
    A two-layer MLP regression head that maps a backbone embedding to a
    scalar hop-rate prediction.  Works in log-space (predicts log1p(hop_rate))
    to compress the wide dynamic range [10, 10000] hops/sec.

DRDO Deliverable: Goal 2 — hop rate estimation module.

Inputs:  backbone feature vector [B, d]
Outputs: predicted hop rate [B, 1]  (in hops/sec, inverse-log-transformed)
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
from src.utils.logger import get_logger

log = get_logger(__name__)


class HopRateRegressionHead(nn.Module):
    """MLP regression head for hop rate prediction.

    Operates in log1p-space internally to handle the wide dynamic range.

    Parameters
    ----------
    in_features:  Dimension of input backbone embedding.
    hidden_dim:   Hidden layer size.
    dropout:      Dropout rate.
    use_log_space: If True, predict log1p(hop_rate) and expm1 at output.
    """

    def __init__(
        self,
        in_features: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        use_log_space: bool = True,
    ) -> None:
        super().__init__()
        self.use_log_space = use_log_space
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        features : [B, in_features]

        Returns
        -------
        Tensor [B, 1]  predicted hop rate in hops/sec (≥ 0)
        """
        raw = self.net(features)          # log1p-space prediction
        if self.use_log_space:
            return torch.expm1(torch.clamp(raw, min=0.0))
        return torch.clamp(raw, min=0.0)

    @staticmethod
    def target_transform(hop_rate: torch.Tensor) -> torch.Tensor:
        """Transform hop rate targets to log1p-space for loss computation."""
        return torch.log1p(hop_rate.float())


class UncertaintyHopRateHead(nn.Module):
    """Regression head with aleatoric uncertainty estimation.

    Outputs both the predicted hop rate and a log-variance, allowing
    the training objective to weight samples by confidence.

    Reference: Kendall & Gal (2017). What Uncertainties Do We Need in
        Bayesian Deep Learning? NeurIPS 2017.
    """

    def __init__(
        self,
        in_features: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.logvar_head = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor):
        """
        Returns
        -------
        mean    : [B, 1]  predicted log1p-hop_rate
        log_var : [B, 1]  predicted log-variance (aleatoric)
        """
        h = self.shared(features)
        mean = self.mean_head(h)
        log_var = self.logvar_head(h)
        return mean, log_var

    @staticmethod
    def gaussian_nll_loss(
        pred_mean: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Heteroscedastic Gaussian NLL loss."""
        precision = torch.exp(-log_var)
        loss = 0.5 * (precision * (pred_mean - target) ** 2 + log_var)
        return loss.mean()


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, D = 8, 256
    feat = torch.randn(B, D)

    head = HopRateRegressionHead(in_features=D)
    pred = head(feat)
    assert pred.shape == (B, 1)
    assert (pred >= 0).all(), "Hop rate must be non-negative"
    log.info("HopRateRegressionHead output: %s  range=[%.1f, %.1f]",
             pred.shape, pred.min().item(), pred.max().item())

    uhead = UncertaintyHopRateHead(in_features=D)
    mean, lv = uhead(feat)
    target = torch.log1p(torch.rand(B, 1) * 5000)
    loss = UncertaintyHopRateHead.gaussian_nll_loss(mean, lv, target)
    log.info("Uncertainty NLL loss: %.4f", loss.item())

    print("regression_head.py self-test: OK")
