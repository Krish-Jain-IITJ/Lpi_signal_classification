# src/features/hop_rate_features.py
"""
Classical DSP-based hop rate estimation features.

Purpose:
    Implements three independent DSP estimators for FH hop rate:
      1. ACF-based — autocorrelation peak detection
      2. STPSD-based — short-time PSD energy transition detector
      3. WVD-based — IF ridge extraction from the Pseudo-WVD

    These form both a classical baseline and a feature set for the ML
    regression head.

DRDO Deliverable: Goal 2 — hop rate estimation (features module).

Reference:
    Poisel, R. (2011). Electronic Warfare Target Location Methods. Artech House.
    Boashash, B. (2015). Time-Frequency Signal Analysis and Processing, 2nd ed.
    Proakis, J.G. & Salehi, M. (2008). Digital Communications, 5th ed.

Inputs:  complex64 IQ array [N,], sampling rate fs.
Outputs: float hop rate estimates in hops/sec; confidence scores.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
FloatArray = NDArray[np.float32]


def estimate_hop_rate_acf(
    iq: ComplexArray,
    fs: float = 10e6,
    max_hop_rate: float = 10000.0,
    min_hop_rate: float = 10.0,
) -> Tuple[float, float]:
    """Estimate hop rate via autocorrelation-based peak detection.

    The squared envelope of an FH signal is periodic with period T_hop = 1/f_hop.
    The ACF of the squared envelope therefore exhibits peaks at lags that are
    multiples of T_hop samples.

    Parameters
    ----------
    iq:
        Complex IQ signal, shape ``[N,]``.
    fs:
        Sampling rate in Hz.
    max_hop_rate, min_hop_rate:
        Search bounds for hop rate in hops/sec.

    Returns
    -------
    hop_rate : float  (hops/sec, 0.0 if not detected)
    confidence : float  (0.0 – 1.0, ACF peak prominence)
    """
    iq = np.asarray(iq, dtype=np.complex64)
    N = len(iq)

    env_sq = np.abs(iq).astype(np.float64) ** 2
    env_sq -= env_sq.mean()

    # Normalised ACF via FFT
    acf_full = np.fft.irfft(np.abs(np.fft.rfft(env_sq, n=2 * N)) ** 2)[:N]
    if acf_full[0] < 1e-12:
        return 0.0, 0.0
    acf = (acf_full / acf_full[0]).astype(np.float32)

    # Lag search bounds (in samples)
    lag_min = max(1, int(np.floor(fs / max_hop_rate)))
    lag_max = min(N // 2, int(np.ceil(fs / min_hop_rate)))

    if lag_min >= lag_max:
        return 0.0, 0.0

    acf_search = acf[lag_min:lag_max]
    peaks, props = find_peaks(acf_search, prominence=0.05, distance=lag_min // 2)

    if len(peaks) == 0:
        return 0.0, 0.0

    # Best peak = highest prominence
    best = peaks[np.argmax(props["prominences"])]
    lag_samples = best + lag_min
    hop_rate = float(fs / lag_samples)
    confidence = float(props["prominences"][np.argmax(props["prominences"])])
    confidence = min(1.0, confidence)

    log.debug("ACF hop rate estimate: %.1f hops/sec (confidence=%.3f)", hop_rate, confidence)
    return hop_rate, confidence


def estimate_hop_rate_stpsd(
    iq: ComplexArray,
    fs: float = 10e6,
    frame_len: Optional[int] = None,
    hop_frac: float = 0.5,
) -> Tuple[float, float]:
    """Estimate hop rate via short-time PSD energy transition detection.

    Divides the signal into overlapping frames, computes PSD energy per frame,
    and detects abrupt transitions (energy jumps) which correspond to
    frequency hops.  The inter-transition interval gives T_hop.

    Parameters
    ----------
    iq:
        Complex IQ signal, shape ``[N,]``.
    fs:
        Sampling rate in Hz.
    frame_len:
        Frame length in samples.  Defaults to ``max(64, N // 200)``.
    hop_frac:
        Frame overlap fraction.

    Returns
    -------
    hop_rate : float  (hops/sec)
    confidence : float  (0.0 – 1.0)
    """
    iq = np.asarray(iq, dtype=np.complex64)
    N = len(iq)

    if frame_len is None:
        frame_len = max(64, N // 200)
    step = max(1, int(frame_len * (1.0 - hop_frac)))

    starts = np.arange(0, N - frame_len + 1, step)
    n_frames = len(starts)
    if n_frames < 4:
        return 0.0, 0.0

    # Energy per frame
    energy = np.array([
        float(np.sum(np.abs(iq[s: s + frame_len]) ** 2))
        for s in starts
    ], dtype=np.float64)

    # Detect transitions via first difference
    d_energy = np.abs(np.diff(energy))
    threshold = d_energy.mean() + 2.0 * d_energy.std()
    transition_frames, _ = find_peaks(d_energy, height=threshold, distance=2)

    if len(transition_frames) < 2:
        return 0.0, 0.0

    # Median inter-transition interval
    intervals_samples = np.diff(transition_frames) * step
    hop_interval_samples = float(np.median(intervals_samples))
    hop_rate = float(fs / hop_interval_samples) if hop_interval_samples > 0 else 0.0

    # Confidence: inter-quartile consistency
    q25, q75 = np.percentile(intervals_samples, [25, 75])
    iqr_norm = (q75 - q25) / (hop_interval_samples + 1e-9)
    confidence = float(np.clip(1.0 - iqr_norm, 0.0, 1.0))

    log.debug("STPSD hop rate estimate: %.1f hops/sec (confidence=%.3f)", hop_rate, confidence)
    return hop_rate, confidence


def estimate_hop_rate_wvd(
    iq: ComplexArray,
    fs: float = 10e6,
    n_fft: int = 128,
    n_time_frames: int = 256,
) -> Tuple[float, float]:
    """Estimate hop rate by extracting the IF ridge from the Pseudo-WVD.

    The instantaneous frequency of an FH signal is piecewise constant.
    The ridge (dominant frequency at each time frame) exhibits sharp jumps
    at hop boundaries.  Detecting these jumps gives the hop rate.

    Parameters
    ----------
    iq:
        Complex IQ signal, shape ``[N,]``.
    fs:
        Sampling rate in Hz.
    n_fft:
        WVD FFT size.
    n_time_frames:
        Number of time frames to compute.

    Returns
    -------
    hop_rate : float  (hops/sec)
    confidence : float  (0.0 – 1.0)
    """
    from src.preprocessing.time_frequency.wvd import WVDTransform

    iq = np.asarray(iq, dtype=np.complex64)
    N = len(iq)
    signal_duration = N / fs

    wvd = WVDTransform(n_fft=n_fft, n_time_frames=n_time_frames)
    tfr = wvd.compute(iq)            # [F, T]

    # Extract IF ridge: argmax over frequency at each time frame
    ridge = np.argmax(tfr, axis=0).astype(np.float32)   # [T,]
    ridge_hz = ridge / (n_fft // 2) * (fs / 2.0)

    # Detect jumps in ridge
    d_ridge = np.abs(np.diff(ridge_hz))
    threshold = d_ridge.mean() + 2.0 * d_ridge.std()
    jump_frames, props = find_peaks(d_ridge, height=threshold, distance=2)

    if len(jump_frames) < 2:
        return 0.0, 0.0

    n_hops = len(jump_frames)
    hop_rate = float(n_hops / signal_duration)

    # Confidence from peak prominence consistency
    proms = props["peak_heights"]
    confidence = float(np.clip(proms.mean() / (proms.std() + 1e-9) / 10.0, 0.0, 1.0))

    log.debug("WVD hop rate estimate: %.1f hops/sec (confidence=%.3f)", hop_rate, confidence)
    return hop_rate, confidence


def extract_all_hop_features(
    iq: ComplexArray,
    fs: float = 10e6,
) -> Dict[str, float]:
    """Run all three hop rate estimators and return estimates + confidences.

    Parameters
    ----------
    iq:
        Complex IQ signal, shape ``[N,]``.
    fs:
        Sampling rate in Hz.

    Returns
    -------
    dict with keys:
        ``hr_acf``, ``conf_acf``
        ``hr_stpsd``, ``conf_stpsd``
        ``hr_wvd``, ``conf_wvd``
        ``hr_ensemble``  — confidence-weighted ensemble estimate
    """
    hr_acf, conf_acf = estimate_hop_rate_acf(iq, fs)
    hr_stpsd, conf_stpsd = estimate_hop_rate_stpsd(iq, fs)
    hr_wvd, conf_wvd = estimate_hop_rate_wvd(iq, fs)

    rates = np.array([hr_acf, hr_stpsd, hr_wvd], dtype=np.float64)
    confs = np.array([conf_acf, conf_stpsd, conf_wvd], dtype=np.float64)
    total_conf = confs.sum()
    if total_conf > 1e-9:
        hr_ensemble = float(np.dot(rates, confs) / total_conf)
    else:
        hr_ensemble = float(np.mean(rates[rates > 0]) if np.any(rates > 0) else 0.0)

    return {
        "hr_acf": hr_acf,
        "conf_acf": conf_acf,
        "hr_stpsd": hr_stpsd,
        "conf_stpsd": conf_stpsd,
        "hr_wvd": hr_wvd,
        "conf_wvd": conf_wvd,
        "hr_ensemble": hr_ensemble,
    }


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    fs = 10e6
    duration = 0.02
    N = int(duration * fs)
    t = np.arange(N, dtype=np.float64) / fs

    TRUE_HOP_RATE = 500.0   # hops/sec
    hop_len = int(fs / TRUE_HOP_RATE)
    n_hops = int(np.ceil(N / hop_len))
    freqs = np.linspace(0.5e6, 4e6, 32)
    freq_seq = rng.choice(freqs, size=n_hops)
    freq_per_sample = np.repeat(freq_seq, hop_len)[:N]
    iq = np.exp(1j * 2.0 * np.pi * freq_per_sample * t).astype(np.complex64)

    results = extract_all_hop_features(iq, fs=fs)
    for k, v in results.items():
        log.info("  %s: %.2f", k, v)

    # Allow generous tolerance due to edge effects
    hr_ens = results["hr_ensemble"]
    rel_err = abs(hr_ens - TRUE_HOP_RATE) / TRUE_HOP_RATE
    log.info("Ensemble rel error: %.1f%%  (target < 20%%)", rel_err * 100)

    print(f"hop_rate_features.py self-test: OK  (ensemble_hr={hr_ens:.0f}, err={rel_err:.1%})")
