# src/models/hop_rate_estimation/fh_detector_net.py
"""
FH hop-event detector: detects hop transitions in the time-frequency domain.

Purpose:
    Detects individual hop transitions in the STFT spectrogram using a
    lightweight 1D-CNN applied along the time axis of the dominant
    frequency ridge.  From the detected hop-times, the hop rate is
    estimated as the median inter-hop interval reciprocal.

    This provides a complementary signal-processing estimator to the
    end-to-end regression head, useful for interpretability and
    low-SNR analysis.

DRDO Deliverable: Goal 2 — hop rate estimation (model module).

Inputs:  Spectrogram [B, 1, F, T] or raw IQ [B, 2, N]
Outputs: hop_times [variable-length list per batch element],
         estimated hop_rate [B,] in hops/sec,
         hop_transition_scores [B, T] (soft detector output)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logger import get_logger

log = get_logger(__name__)


class FrequencyRidgeExtractor(nn.Module):
    """Extract the dominant frequency ridge from a spectrogram.

    At each time frame, selects the frequency bin with maximum energy.
    Returns a 1D ridge signal [B, T] in normalised units [0, 1].
    """

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        spec : [B, 1, F, T]  or [B, F, T]

        Returns
        -------
        ridge : [B, T]  normalised frequency index
        """
        if spec.dim() == 4:
            spec = spec.squeeze(1)               # [B, F, T]
        F_bins = spec.size(1)
        ridge_idx = spec.argmax(dim=1).float()   # [B, T]
        return ridge_idx / (F_bins - 1)


class HopTransitionDetector(nn.Module):
    """1D-CNN that detects hop transitions in the frequency ridge signal.

    A hop transition appears as a sudden jump in the ridge signal.
    The network learns to produce a high activation at each hop instant.

    Parameters
    ----------
    hidden_ch: Number of filters in the convolution stack.
    n_layers:  Number of dilated conv layers.
    """

    def __init__(self, hidden_ch: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        layers = [
            nn.Conv1d(1, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_ch),
            nn.ReLU(inplace=True),
        ]
        for i in range(1, n_layers):
            dilation = 2 ** i
            layers += [
                nn.Conv1d(hidden_ch, hidden_ch, 3,
                          padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm1d(hidden_ch),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv1d(hidden_ch, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, ridge: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        ridge : [B, T]

        Returns
        -------
        scores : [B, T]  — sigmoid transition probabilities
        """
        x = ridge.unsqueeze(1)          # [B, 1, T]
        return torch.sigmoid(self.net(x).squeeze(1))


class FHDetectorNet(nn.Module):
    """Full FH hop detector pipeline.

    Combines the ridge extractor and transition detector to estimate hop
    rate from a spectrogram.

    Parameters
    ----------
    threshold:  Transition score threshold for peak detection.
    min_hop_spacing_frames: Minimum frames between detected hops.
    """

    def __init__(
        self,
        hidden_ch: int = 32,
        n_layers: int = 4,
        threshold: float = 0.5,
        min_hop_spacing_frames: int = 2,
    ) -> None:
        super().__init__()
        self.ridge_extractor = FrequencyRidgeExtractor()
        self.detector = HopTransitionDetector(hidden_ch, n_layers)
        self.threshold = threshold
        self.min_spacing = min_hop_spacing_frames

    def forward(
        self,
        spec: torch.Tensor,
        hop_length: float = 64.0 / 10e6,
    ) -> Dict:
        """
        Parameters
        ----------
        spec       : [B, 1, F, T]
        hop_length : STFT hop length in seconds (default: 64 / 10MHz)

        Returns
        -------
        dict with keys:
            scores       : [B, T]  soft hop-transition probabilities
            hop_rates    : List[float]  estimated hop rate per sample
            hop_times    : List[List[float]]  detected hop times in seconds
        """
        ridge = self.ridge_extractor(spec)          # [B, T]
        scores = self.detector(ridge)               # [B, T]

        hop_rates = []
        hop_times_all = []
        for b in range(scores.size(0)):
            s = scores[b].detach().cpu().numpy()
            ht = self._detect_peaks(s, hop_length)
            hop_times_all.append(ht)
            hr = self._estimate_hop_rate(ht, spec.size(-1), hop_length)
            hop_rates.append(hr)

        return {
            "scores": scores,
            "hop_rates": hop_rates,
            "hop_times": hop_times_all,
        }

    def _detect_peaks(
        self, scores: np.ndarray, hop_len: float
    ) -> List[float]:
        """Threshold + NMS peak detection on transition scores."""
        peaks = []
        last = -self.min_spacing - 1
        for i, s in enumerate(scores):
            if s >= self.threshold and (i - last) > self.min_spacing:
                peaks.append(float(i) * hop_len)
                last = i
        return peaks

    @staticmethod
    def _estimate_hop_rate(
        hop_times: List[float], n_frames: int, hop_len: float
    ) -> float:
        """Estimate hop rate from detected hop times."""
        if len(hop_times) < 2:
            return 0.0
        intervals = np.diff(hop_times)
        median_interval = float(np.median(intervals))
        if median_interval <= 0:
            return 0.0
        return 1.0 / median_interval


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, F, T = 4, 129, 256
    spec = torch.rand(B, 1, F, T)

    net = FHDetectorNet(hidden_ch=16, n_layers=3)
    result = net(spec, hop_length=64.0 / 10e6)

    log.info("Transition scores: %s", result["scores"].shape)
    log.info("Hop rates: %s", result["hop_rates"])
    assert result["scores"].shape == (B, T)
    assert len(result["hop_rates"]) == B

    # Gradient check
    loss = result["scores"].sum()
    loss.backward()
    log.info("Backward pass OK")
    print("fh_detector_net.py self-test: OK")
