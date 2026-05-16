# src/direction_finder/tdoa_fdoa.py
"""
TDOA / FDOA estimation for passive geolocation of LPI emitters.

Purpose:
    Estimates Time Difference of Arrival (TDOA) and Frequency Difference of
    Arrival (FDOA) between two sensor channels using cross-ambiguity function
    (CAF).  These measurements feed a geolocation solver to geolocate
    frequency-hopping emitters.

DRDO Deliverable: Goal 3 — direction finder (TDOA/FDOA sub-module).
"""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from typing import Tuple, Optional
from src.utils.logger import get_logger
log = get_logger(__name__)


def cross_ambiguity_function(
    x1: NDArray[np.complex64],
    x2: NDArray[np.complex64],
    fs: float = 10e6,
    max_delay_samples: int = 500,
    max_doppler_hz: float = 5000.0,
    n_doppler_bins: int = 101,
) -> Tuple[NDArray, NDArray, NDArray]:
    """Compute the Cross-Ambiguity Function (CAF) between two sensor signals.

    CAF(τ, f_d) = ∫ x₁(t) · x₂*(t - τ) · exp(-j2πf_d·t) dt

    Parameters
    ----------
    x1, x2: Signals from sensors 1 and 2, shape [N,].
    fs:      Sampling rate in Hz.
    max_delay_samples: Max TDOA search range (samples).
    max_doppler_hz:    Max FDOA search range (Hz).
    n_doppler_bins:    Number of Doppler frequency bins.

    Returns
    -------
    caf_mag  : [n_doppler, n_delay]  magnitude of CAF
    delays   : [n_delay,]  delay values in seconds
    dopplers : [n_doppler,] Doppler frequency values in Hz
    """
    x1 = np.asarray(x1, dtype=np.complex64)
    x2 = np.asarray(x2, dtype=np.complex64)
    N = min(len(x1), len(x2))
    x1, x2 = x1[:N], x2[:N]
    t = np.arange(N, dtype=np.float64) / fs

    delays_samp = np.arange(-max_delay_samples, max_delay_samples + 1)
    dopplers = np.linspace(-max_doppler_hz, max_doppler_hz, n_doppler_bins)

    caf = np.zeros((n_doppler_bins, len(delays_samp)), dtype=np.float32)
    for di, fd in enumerate(dopplers):
        x2_shifted = x2 * np.exp(-1j * 2 * np.pi * fd * t).astype(np.complex64)
        for ti, tau in enumerate(delays_samp):
            if tau >= 0:
                prod = x1[tau:] * np.conj(x2_shifted[:N-tau]) if tau < N else np.array([0j])
            else:
                prod = x1[:N+tau] * np.conj(x2_shifted[-tau:])
            caf[di, ti] = float(np.abs(np.sum(prod)))

    delays_sec = delays_samp / fs
    return caf, delays_sec, dopplers


def estimate_tdoa_fdoa(
    x1: NDArray[np.complex64],
    x2: NDArray[np.complex64],
    fs: float = 10e6,
    max_delay_samples: int = 200,
    max_doppler_hz: float = 2000.0,
) -> Tuple[float, float, float]:
    """Estimate TDOA and FDOA from two sensor signals.

    Returns
    -------
    tdoa_sec : float  — time difference of arrival in seconds
    fdoa_hz  : float  — frequency difference of arrival in Hz
    confidence : float — normalised peak value of CAF (0-1)
    """
    caf, delays, dopplers = cross_ambiguity_function(
        x1, x2, fs=fs,
        max_delay_samples=max_delay_samples,
        max_doppler_hz=max_doppler_hz,
        n_doppler_bins=51,
    )
    peak_idx = np.unravel_index(caf.argmax(), caf.shape)
    tdoa = float(delays[peak_idx[1]])
    fdoa = float(dopplers[peak_idx[0]])
    confidence = float(caf[peak_idx] / (caf.max() + 1e-9))
    log.debug("TDOA=%.3e sec  FDOA=%.1f Hz  conf=%.3f", tdoa, fdoa, confidence)
    return tdoa, fdoa, confidence


def gcc_phat_tdoa(
    x1: NDArray[np.complex64],
    x2: NDArray[np.complex64],
    fs: float = 10e6,
) -> float:
    """Fast GCC-PHAT TDOA estimate (no Doppler search).

    Generalised Cross-Correlation with Phase Transform whitening.
    Suitable for stationary or slow-moving emitters.

    Returns: tdoa_sec (float)
    """
    x1 = np.asarray(x1, dtype=np.complex64)
    x2 = np.asarray(x2, dtype=np.complex64)
    N = max(len(x1), len(x2))
    X1 = np.fft.fft(x1, n=2*N)
    X2 = np.fft.fft(x2, n=2*N)
    R = X1 * np.conj(X2)
    R_phat = R / (np.abs(R) + 1e-12)
    gcc = np.real(np.fft.ifft(R_phat))
    gcc_shifted = np.fft.fftshift(gcc)
    peak = int(np.argmax(gcc_shifted)) - N
    return float(peak) / fs


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    fs = 10e6; N = 2048
    TRUE_TDOA = 50 / fs   # 50 samples
    t = np.arange(N) / fs
    sig = np.exp(1j * 2 * np.pi * 1e6 * t).astype(np.complex64)
    noise = (rng.standard_normal(N) + 1j*rng.standard_normal(N)).astype(np.complex64) * 0.05
    x1 = sig + noise
    delay = 50
    x2 = np.concatenate([np.zeros(delay, dtype=np.complex64), sig[:N-delay]]) + noise

    tdoa, fdoa, conf = estimate_tdoa_fdoa(x1, x2, fs=fs, max_delay_samples=100)
    log.info("TDOA=%.3e sec (true=%.3e)  FDOA=%.1f Hz  conf=%.3f", tdoa, TRUE_TDOA, fdoa, conf)
    assert abs(tdoa - TRUE_TDOA) < 5/fs, f"TDOA error too large: {tdoa:.2e}"

    gcc_tdoa = gcc_phat_tdoa(x1, x2, fs=fs)
    log.info("GCC-PHAT TDOA=%.3e sec (true=%.3e)", gcc_tdoa, TRUE_TDOA)
    print("tdoa_fdoa.py self-test: OK")
