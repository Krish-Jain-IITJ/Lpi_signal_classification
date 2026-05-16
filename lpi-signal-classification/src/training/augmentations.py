# src/training/augmentations.py
"""
Data augmentation transforms for LPI signal training.

Purpose:
    Provides SpecAugment, SNR jitter, time-shift, and frequency-shift
    augmentations that operate on PyTorch tensors (both single samples
    and batches) to improve model generalisation.

DRDO Deliverable: Goal 1 — training pipeline (training module).

Reference:
    Park, D.S. et al. (2019). SpecAugment: A Simple Data Augmentation
    Method for Automatic Speech Recognition. Interspeech.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from src.utils.logger import get_logger

log = get_logger(__name__)


class SpecAugment(torch.nn.Module):
    """Time and frequency masking on spectrograms (SpecAugment).

    Parameters
    ----------
    time_mask_param:
        Maximum width of each time mask in frames.
    freq_mask_param:
        Maximum width of each frequency mask in bins.
    n_time_masks:
        Number of time masks to apply.
    n_freq_masks:
        Number of frequency masks to apply.
    mask_value:
        Value to fill masked regions (default 0.0).
    """

    def __init__(
        self,
        time_mask_param: int = 10,
        freq_mask_param: int = 10,
        n_time_masks: int = 2,
        n_freq_masks: int = 2,
        mask_value: float = 0.0,
    ) -> None:
        super().__init__()
        self.time_mask_param = time_mask_param
        self.freq_mask_param = freq_mask_param
        self.n_time_masks = n_time_masks
        self.n_freq_masks = n_freq_masks
        self.mask_value = mask_value

    def forward(self, spec: Tensor) -> Tensor:
        """Apply SpecAugment to a spectrogram tensor.

        Parameters
        ----------
        spec:
            Spectrogram, shape ``[..., F, T]``.

        Returns
        -------
        Tensor  same shape as input.
        """
        spec = spec.clone()
        F, T = spec.shape[-2], spec.shape[-1]

        # Frequency masks
        for _ in range(self.n_freq_masks):
            f = random.randint(0, min(self.freq_mask_param, F))
            f0 = random.randint(0, max(0, F - f))
            spec[..., f0: f0 + f, :] = self.mask_value

        # Time masks
        for _ in range(self.n_time_masks):
            t = random.randint(0, min(self.time_mask_param, T))
            t0 = random.randint(0, max(0, T - t))
            spec[..., :, t0: t0 + t] = self.mask_value

        return spec


class SNRJitter(torch.nn.Module):
    """Randomly shift the effective SNR of an IQ tensor by adding noise.

    Parameters
    ----------
    delta_db:
        Maximum SNR jitter in dB (applied as ±delta_db).
    """

    def __init__(self, delta_db: float = 3.0) -> None:
        super().__init__()
        self.delta_db = delta_db

    def forward(self, iq: Tensor) -> Tensor:
        """Add random AWGN jitter to IQ tensor.

        Parameters
        ----------
        iq:
            IQ tensor, shape ``[2, N]`` or ``[B, 2, N]``.

        Returns
        -------
        Tensor  same shape.
        """
        shift_db = random.uniform(-self.delta_db, self.delta_db)
        snr_linear = 10.0 ** (shift_db / 10.0)

        # Treat iq as complex: channels 0, 1 = real, imag
        power = iq.pow(2).mean()
        noise_power = power / max(snr_linear, 1e-6)
        noise = torch.randn_like(iq) * torch.sqrt(noise_power / 2.0)
        return iq + noise


class TimeShift(torch.nn.Module):
    """Circular time-shift of IQ signal.

    Parameters
    ----------
    max_shift_fraction:
        Maximum shift as a fraction of signal length (e.g. 0.10 = ±10%).
    """

    def __init__(self, max_shift_fraction: float = 0.10) -> None:
        super().__init__()
        self.max_shift_fraction = max_shift_fraction

    def forward(self, iq: Tensor) -> Tensor:
        """Apply circular time shift.

        Parameters
        ----------
        iq:
            IQ tensor, shape ``[2, N]`` or ``[B, 2, N]``.

        Returns
        -------
        Tensor  same shape.
        """
        N = iq.shape[-1]
        max_shift = max(1, int(N * self.max_shift_fraction))
        shift = random.randint(-max_shift, max_shift)
        return torch.roll(iq, shifts=shift, dims=-1)


class FreqShift(torch.nn.Module):
    """Apply a random frequency shift to an IQ signal.

    Multiplies the complex signal by ``exp(j 2π Δf/fs · n)`` which
    shifts the spectrum by ``Δf`` Hz.

    Parameters
    ----------
    max_shift_fraction:
        Maximum shift as a fraction of sampling rate.
    fs:
        Sampling rate in Hz (used only for logging; the shift is applied
        fractionally regardless).
    """

    def __init__(self, max_shift_fraction: float = 0.05, fs: float = 10e6) -> None:
        super().__init__()
        self.max_shift_fraction = max_shift_fraction
        self.fs = fs

    def forward(self, iq: Tensor) -> Tensor:
        """Apply frequency shift via complex rotation.

        Parameters
        ----------
        iq:
            IQ tensor, shape ``[2, N]`` (channels: real, imag).

        Returns
        -------
        Tensor  shape ``[2, N]``.
        """
        N = iq.shape[-1]
        delta_f = random.uniform(-self.max_shift_fraction, self.max_shift_fraction)
        n = torch.arange(N, dtype=torch.float32, device=iq.device)
        cos_w = torch.cos(2.0 * torch.pi * delta_f * n)
        sin_w = torch.sin(2.0 * torch.pi * delta_f * n)

        # Complex multiplication: (I + jQ) * (cos + j sin)
        if iq.ndim == 2:
            I, Q = iq[0], iq[1]
            I_new = I * cos_w - Q * sin_w
            Q_new = I * sin_w + Q * cos_w
            return torch.stack([I_new, Q_new], dim=0)
        else:
            # Batch [B, 2, N]
            I, Q = iq[:, 0], iq[:, 1]
            I_new = I * cos_w - Q * sin_w
            Q_new = I * sin_w + Q * cos_w
            return torch.stack([I_new, Q_new], dim=1)


class AugmentationPipeline(torch.nn.Module):
    """Chain multiple augmentations, each applied with independent probability.

    Parameters
    ----------
    augmentations:
        List of ``(transform, probability)`` tuples.
    """

    def __init__(self, augmentations: List[Tuple[torch.nn.Module, float]]) -> None:
        super().__init__()
        self.augmentations = augmentations

    def forward(self, iq: Tensor, spec: Optional[Tensor] = None):
        """Apply pipeline to IQ (and optionally spectrogram) tensors.

        Parameters
        ----------
        iq:
            IQ tensor, shape ``[2, N]``.
        spec:
            Spectrogram tensor, shape ``[1, F, T]`` (optional).

        Returns
        -------
        iq, spec  (spec unchanged if *None*).
        """
        for aug, prob in self.augmentations:
            if random.random() < prob:
                if isinstance(aug, SpecAugment):
                    if spec is not None:
                        spec = aug(spec)
                else:
                    iq = aug(iq)
        return iq, spec


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(42)
    N = 1024
    iq = torch.randn(2, N)
    spec = torch.rand(1, 129, 64)

    sa = SpecAugment(time_mask_param=10, freq_mask_param=10)
    spec_aug = sa(spec.clone())
    assert spec_aug.shape == spec.shape

    snr = SNRJitter(delta_db=3.0)
    iq_snr = snr(iq)
    assert iq_snr.shape == iq.shape

    ts = TimeShift(max_shift_fraction=0.1)
    iq_ts = ts(iq)
    assert iq_ts.shape == iq.shape

    fs = FreqShift(max_shift_fraction=0.05)
    iq_fs = fs(iq)
    assert iq_fs.shape == iq.shape

    pipeline = AugmentationPipeline([
        (snr, 0.5), (ts, 0.5), (fs, 0.3), (sa, 0.5),
    ])
    iq_out, spec_out = pipeline(iq.clone(), spec.clone())
    assert iq_out.shape == iq.shape
    assert spec_out.shape == spec.shape

    log.info("All augmentation self-tests passed.")
    print("augmentations.py self-test: OK")
