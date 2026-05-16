# src/preprocessing/normalization.py
"""
IQ and spectrogram normalisation utilities.

Purpose:
    Provides per-sample and streaming normalisation functions used in the
    preprocessing and inference pipelines to ensure consistent input
    statistics for the deep learning models.

DRDO Deliverable: Goal 1–4 — preprocessing and real-time inference pipeline.

Inputs:  complex64 IQ array [N,] or [B, N]; float32 spectrogram [F, T].
Outputs: Normalised arrays of the same shapes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Optional, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
FloatArray = NDArray[np.float32]


# ─────────────────────────────────────────────────────────────────────────── #
# Standalone functions
# ─────────────────────────────────────────────────────────────────────────── #

def normalize_iq(iq: ComplexArray) -> ComplexArray:
    """Zero-mean, unit-variance normalisation applied to I and Q separately.

    Parameters
    ----------
    iq:
        Complex IQ array, shape ``[N,]`` or ``[B, N]``.

    Returns
    -------
    ComplexArray
        Normalised complex array, same shape.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    I = iq.real.astype(np.float64)
    Q = iq.imag.astype(np.float64)

    I = (I - I.mean()) / (I.std() + 1e-9)
    Q = (Q - Q.mean()) / (Q.std() + 1e-9)
    return (I + 1j * Q).astype(np.complex64)


def normalize_power(iq: ComplexArray) -> ComplexArray:
    """Scale IQ signal to unit average power.

    Average power P = E[|x|^2] is set to 1.0.

    Parameters
    ----------
    iq:
        Complex IQ array, shape ``[N,]`` or ``[B, N]``.

    Returns
    -------
    ComplexArray
        Power-normalised IQ, same shape.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    power = np.mean(np.abs(iq) ** 2)
    if power < 1e-15:
        return iq
    return (iq / np.sqrt(power)).astype(np.complex64)


def normalize_spectrogram(
    spec: FloatArray,
    method: str = "minmax",
) -> FloatArray:
    """Normalise a spectrogram to [0, 1] or zero-mean unit-variance.

    Parameters
    ----------
    spec:
        Float spectrogram, shape ``[F, T]`` or ``[B, F, T]``.
    method:
        ``"minmax"`` (default) normalises to [0, 1];
        ``"zscore"`` normalises to zero mean and unit variance.

    Returns
    -------
    FloatArray
        Normalised spectrogram.
    """
    spec = np.asarray(spec, dtype=np.float32)
    if method == "minmax":
        mn, mx = spec.min(), spec.max()
        if mx > mn:
            return ((spec - mn) / (mx - mn)).astype(np.float32)
        return np.zeros_like(spec)
    elif method == "zscore":
        mu, sigma = spec.mean(), spec.std()
        return ((spec - mu) / (sigma + 1e-9)).astype(np.float32)
    else:
        raise ValueError(f"Unknown normalisation method: {method!r}")


# ─────────────────────────────────────────────────────────────────────────── #
# Online / streaming normaliser
# ─────────────────────────────────────────────────────────────────────────── #

class RunningNormalizer:
    """Online normaliser with Welford's method for streaming inference.

    Maintains a running mean and variance of the IQ magnitude without
    storing the entire signal, suitable for real-time EW processing.

    Parameters
    ----------
    ema_alpha:
        Exponential moving average smoothing factor for mean/variance
        updates (0 < α < 1).  Smaller values give smoother but slower
        adaptation.
    """

    def __init__(self, ema_alpha: float = 0.01) -> None:
        self.ema_alpha = float(ema_alpha)
        self._mean: float = 0.0
        self._var: float = 1.0
        self._n: int = 0

    def update(self, iq: ComplexArray) -> None:
        """Update running statistics with new IQ samples.

        Parameters
        ----------
        iq:
            New IQ samples, shape ``[N,]``.
        """
        iq = np.asarray(iq, dtype=np.complex64)
        mag = np.abs(iq).astype(np.float64)
        batch_mean = float(mag.mean())
        batch_var = float(mag.var())

        if self._n == 0:
            self._mean = batch_mean
            self._var = batch_var
        else:
            self._mean = (1 - self.ema_alpha) * self._mean + self.ema_alpha * batch_mean
            self._var = (1 - self.ema_alpha) * self._var + self.ema_alpha * batch_var
        self._n += len(iq)

    def normalize(self, iq: ComplexArray) -> ComplexArray:
        """Normalise IQ samples using current running statistics.

        Parameters
        ----------
        iq:
            Complex IQ array, shape ``[N,]``.

        Returns
        -------
        ComplexArray
            Normalised IQ using running mean/std of magnitude.
        """
        iq = np.asarray(iq, dtype=np.complex64)
        std = float(np.sqrt(max(self._var, 1e-9)))
        return ((iq - self._mean) / std).astype(np.complex64)

    def reset(self) -> None:
        """Reset running statistics."""
        self._mean = 0.0
        self._var = 1.0
        self._n = 0

    @property
    def stats(self) -> Tuple[float, float, int]:
        """Return ``(mean, variance, n_samples_seen)``."""
        return self._mean, self._var, self._n


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 10_000
    iq = (5.0 * rng.standard_normal(N) + 3.0 + 1j * (2.0 * rng.standard_normal(N) + 1.0)).astype(np.complex64)

    # normalize_iq
    niq = normalize_iq(iq)
    assert abs(niq.real.mean()) < 0.01, "I mean not zero"
    assert abs(niq.real.std() - 1.0) < 0.01, "I std not 1"
    log.info("normalize_iq: I_mean=%.4f, I_std=%.4f", niq.real.mean(), niq.real.std())

    # normalize_power
    piq = normalize_power(iq)
    assert abs(np.mean(np.abs(piq) ** 2) - 1.0) < 0.01, "Power not 1"
    log.info("normalize_power: avg_power=%.4f", np.mean(np.abs(piq) ** 2))

    # spectrogram
    spec = rng.uniform(0, 10, (128, 64)).astype(np.float32)
    ns = normalize_spectrogram(spec, "minmax")
    assert abs(ns.min()) < 1e-6 and abs(ns.max() - 1.0) < 1e-6

    # running normalizer
    rn = RunningNormalizer(ema_alpha=0.05)
    for i in range(10):
        rn.update(iq[i * 1000: (i + 1) * 1000])
    norm_iq = rn.normalize(iq[:100])
    log.info("RunningNormalizer stats: mean=%.4f, var=%.4f, n=%d", *rn.stats)

    print("normalization.py self-test: OK")
