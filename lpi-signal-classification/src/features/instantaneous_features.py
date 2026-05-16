# src/features/instantaneous_features.py
"""
Instantaneous amplitude, phase, and frequency feature extraction.

Purpose:
    Extracts instantaneous signal attributes via the Hilbert transform
    analytic signal representation.  These features capture temporal dynamics
    (e.g., phase jumps at BPSK symbol boundaries, frequency discontinuities
    at FH hop events) that are invisible to power spectral density alone.

DRDO Deliverable: Goal 1 & 2 — feature extraction (features module).

Reference:
    Boashash, B. (1992). Estimating and interpreting the instantaneous
    frequency of a signal. Proc. IEEE, 80(4), 520–568.

Inputs:  complex64 IQ array [N,], sampling rate fs.
Outputs: dict of instantaneous feature arrays and derived statistics.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.signal import hilbert

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
FloatArray = NDArray[np.float32]


def extract_ia(iq: ComplexArray) -> FloatArray:
    """Compute the Instantaneous Amplitude (IA) via the analytic signal envelope.

    If *iq* is already a complex analytic signal (as expected), the envelope is
    simply ``|iq[n]|``.  If real-valued input is detected the Hilbert transform
    is applied first.

    Parameters
    ----------
    iq:
        IQ signal, shape ``[N,]``.

    Returns
    -------
    FloatArray
        Instantaneous amplitude, shape ``[N,]``.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    if np.all(iq.imag == 0):
        # Real signal — compute analytic via Hilbert
        analytic = hilbert(iq.real)
    else:
        analytic = iq
    return np.abs(analytic).astype(np.float32)


def extract_ip(iq: ComplexArray) -> FloatArray:
    """Compute the Instantaneous Phase (IP), unwrapped.

    Parameters
    ----------
    iq:
        IQ signal, shape ``[N,]``.

    Returns
    -------
    FloatArray
        Unwrapped instantaneous phase in radians, shape ``[N,]``.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    wrapped = np.angle(iq).astype(np.float64)
    return np.unwrap(wrapped).astype(np.float32)


def extract_if(iq: ComplexArray, fs: float = 10e6) -> FloatArray:
    """Compute the Instantaneous Frequency (IF) via the derivative of phase.

    Uses the central-difference approximation:
        IF[n] ≈ (φ[n+1] - φ[n-1]) / (4π Δt)

    Parameters
    ----------
    iq:
        IQ signal, shape ``[N,]``.
    fs:
        Sampling rate in Hz.

    Returns
    -------
    FloatArray
        Instantaneous frequency in Hz, shape ``[N,]``.
        Edge samples are replicated from nearest interior estimate.
    """
    phase = extract_ip(iq).astype(np.float64)
    dt = 1.0 / fs
    # Central difference
    if_raw = np.gradient(phase, dt) / (2.0 * np.pi)
    return if_raw.astype(np.float32)


def extract_all(iq: ComplexArray, fs: float = 10e6) -> Dict[str, object]:
    """Extract all instantaneous features plus derived statistics.

    Parameters
    ----------
    iq:
        Complex IQ array, shape ``[N,]``.
    fs:
        Sampling rate in Hz.

    Returns
    -------
    dict with keys:
        ``ia``              – ndarray [N,], instantaneous amplitude
        ``ip``              – ndarray [N,], instantaneous phase (rad)
        ``if_hz``           – ndarray [N,], instantaneous frequency (Hz)
        ``ia_mean``         – float, mean IA
        ``ia_std``          – float, std of IA
        ``ia_max``          – float, max IA
        ``ip_variance``     – float, variance of unwrapped phase
        ``if_mean``         – float, mean IF
        ``if_std``          – float, std of IF
        ``if_range``        – float, IF range (max – min)
        ``if_n_crossings``  – int, # zero-crossings of demeaned IF (proxy
                              for hop events)
        ``if_entropy``      – float, spectral entropy of IF histogram
    """
    iq = np.asarray(iq, dtype=np.complex64)

    ia = extract_ia(iq)
    ip = extract_ip(iq)
    if_hz = extract_if(iq, fs)

    # Derived stats
    ia_mean = float(ia.mean())
    ia_std = float(ia.std())
    ia_max = float(ia.max())
    ip_variance = float(ip.var())

    if_mean = float(if_hz.mean())
    if_std = float(if_hz.std())
    if_range = float(if_hz.max() - if_hz.min())

    # Zero crossings of de-meaned IF → proxy for discontinuities / hops
    demeaned = if_hz - if_mean
    if_crossings = int(np.sum(np.diff(np.sign(demeaned)) != 0))

    # IF histogram entropy
    hist, _ = np.histogram(if_hz, bins=64, density=True)
    hist = hist + 1e-12
    hist /= hist.sum()
    if_entropy = float(-np.sum(hist * np.log(hist)))

    return {
        "ia": ia,
        "ip": ip,
        "if_hz": if_hz,
        "ia_mean": ia_mean,
        "ia_std": ia_std,
        "ia_max": ia_max,
        "ip_variance": ip_variance,
        "if_mean": if_mean,
        "if_std": if_std,
        "if_range": if_range,
        "if_n_crossings": if_crossings,
        "if_entropy": if_entropy,
    }


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    fs = 10e6
    N = 10_000
    t = np.arange(N, dtype=np.float32) / fs

    # FH signal: two frequencies
    iq_fh = np.where(
        t < 0.0005,
        np.exp(1j * 2 * np.pi * 1e6 * t),
        np.exp(1j * 2 * np.pi * 2e6 * t),
    ).astype(np.complex64)

    feats = extract_all(iq_fh, fs=fs)
    log.info("IA mean=%.4f, IF mean=%.1f Hz, IF range=%.1f Hz",
             feats["ia_mean"], feats["if_mean"], feats["if_range"])
    log.info("IF zero crossings: %d, IF entropy: %.4f",
             feats["if_n_crossings"], feats["if_entropy"])

    assert feats["ia"].shape == (N,)
    assert feats["ip"].shape == (N,)
    assert feats["if_hz"].shape == (N,)
    # For a pure tone, IF should be approximately constant
    t_single = np.arange(N, dtype=np.float32) / fs
    iq_tone = np.exp(1j * 2 * np.pi * 1.5e6 * t_single).astype(np.complex64)
    f_single = extract_all(iq_tone, fs=fs)
    assert abs(f_single["if_mean"] - 1.5e6) < 1e4, "IF estimate off"

    print("instantaneous_features.py self-test: OK")
