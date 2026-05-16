# src/signal_generation/lpi_waveforms.py
"""
LPI waveform synthesis functions.

Purpose:
    Provides standalone functions for generating FHSS, DSSS, LFM, BPSK-LPI,
    and hybrid LPI waveforms.  Each function returns a complex64 IQ array
    and a metadata dict conforming to the project interface contract.

DRDO Deliverable: Goal 1 — LPI waveform diversity for dataset generation.

Inputs:  parametric keyword arguments per waveform type.
Outputs: (iq: np.ndarray [N,], metadata: dict)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Dict, Optional, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
Metadata = Dict


# ─────────────────────────────────────────────────────────────────────────── #
# FHSS
# ─────────────────────────────────────────────────────────────────────────── #

def generate_fhss(
    fs: float = 10e6,
    duration: float = 0.01,
    hop_rate: float = 500.0,
    freq_min: float = 1e6,
    freq_max: float = 4e6,
    n_channels: int = 32,
    seed: Optional[int] = None,
) -> Tuple[ComplexArray, Metadata]:
    """Generate a Frequency-Hopping Spread Spectrum (FHSS) waveform.

    Uses a pseudo-random channel sequence derived from *seed* (reproducible).

    Parameters
    ----------
    fs, duration, hop_rate, freq_min, freq_max, n_channels, seed:
        Standard FHSS parameters.

    Returns
    -------
    iq : ComplexArray  [N,]
    metadata : dict
    """
    rng = np.random.default_rng(seed)
    N = int(np.round(duration * fs))
    t = np.arange(N, dtype=np.float64) / fs
    freq_grid = np.linspace(freq_min, freq_max, n_channels)

    hop_len = max(1, int(np.round(fs / hop_rate)))
    n_hops = int(np.ceil(N / hop_len))
    ch_seq = rng.integers(0, n_channels, size=n_hops)
    freq_per_sample = np.repeat(freq_grid[ch_seq], hop_len)[:N]

    phase = 2.0 * np.pi * freq_per_sample * t
    iq = np.exp(1j * phase).astype(np.complex64)

    hop_times = (np.arange(n_hops) * hop_len / fs).tolist()
    hop_freqs = freq_grid[ch_seq].tolist()

    label = 1 if hop_rate <= 1000.0 else 2
    meta: Metadata = {
        "signal_class": label,
        "hop_rate": float(n_hops / duration),
        "snr_db": 0.0, "carrier_freq": 0.0, "fs": fs,
        "hop_times": hop_times, "hop_freqs": hop_freqs, "duration": duration,
        "waveform": "FHSS", "n_channels": n_channels,
    }
    return iq, meta


# ─────────────────────────────────────────────────────────────────────────── #
# DSSS
# ─────────────────────────────────────────────────────────────────────────── #

def generate_dsss(
    fs: float = 10e6,
    duration: float = 0.01,
    chip_rate: float = 5e6,
    code_length: int = 63,
    spreading_code: Optional[NDArray] = None,
    seed: Optional[int] = None,
) -> Tuple[ComplexArray, Metadata]:
    """Generate a Direct Sequence Spread Spectrum (DSSS) waveform.

    The data stream is a PN-sequence spread by *spreading_code* (m-sequence
    by default).

    Parameters
    ----------
    chip_rate:
        Chip rate in chips/sec (must be ≤ fs/2).
    code_length:
        Length of the spreading code (default 63 for a 6-tap m-sequence).
    spreading_code:
        Optional external spreading code array (±1).  If *None*, a random
        PN sequence is generated.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    iq : ComplexArray  [N,]
    metadata : dict
    """
    rng = np.random.default_rng(seed)
    N = int(np.round(duration * fs))
    samples_per_chip = max(1, int(np.round(fs / chip_rate)))

    if spreading_code is None:
        code = 2 * rng.integers(0, 2, size=code_length).astype(np.float32) - 1
    else:
        code = np.asarray(spreading_code, dtype=np.float32)
        code_length = len(code)

    # Repeat code to cover signal duration
    n_chips = int(np.ceil(N / samples_per_chip))
    full_code = np.tile(code, int(np.ceil(n_chips / code_length)))[:n_chips]
    chip_waveform = np.repeat(full_code, samples_per_chip)[:N]

    # Data BPSK (1 bit per code period)
    n_bits = int(np.ceil(N / (samples_per_chip * code_length)))
    bits = 2 * rng.integers(0, 2, size=n_bits).astype(np.float32) - 1
    bit_waveform = np.repeat(bits, samples_per_chip * code_length)[:N]

    iq = (chip_waveform * bit_waveform).astype(np.complex64)

    meta: Metadata = {
        "signal_class": 0,           # classified as Burst / LPI-class TBD
        "hop_rate": 0.0, "snr_db": 0.0, "carrier_freq": 0.0, "fs": fs,
        "hop_times": [], "hop_freqs": [], "duration": duration,
        "waveform": "DSSS", "chip_rate": chip_rate,
        "code_length": code_length,
        "spreading_code": code.tolist(),
    }
    return iq, meta


# ─────────────────────────────────────────────────────────────────────────── #
# LFM Chirp
# ─────────────────────────────────────────────────────────────────────────── #

def generate_lfm(
    fs: float = 10e6,
    duration: float = 0.01,
    bandwidth: float = 4e6,
    start_freq: Optional[float] = None,
    upchirp: bool = True,
) -> Tuple[ComplexArray, Metadata]:
    """Generate a Linear Frequency Modulation (LFM / chirp) waveform.

    Parameters
    ----------
    bandwidth:
        Total frequency sweep in Hz.
    start_freq:
        Starting frequency; defaults to ``-bandwidth/2`` (centred).
    upchirp:
        If *True* frequency increases with time; else decreases.

    Returns
    -------
    iq : ComplexArray  [N,]
    metadata : dict
    """
    N = int(np.round(duration * fs))
    t = np.arange(N, dtype=np.float64) / fs
    f0 = start_freq if start_freq is not None else -bandwidth / 2.0
    chirp_rate = bandwidth / duration if duration > 0 else 0.0
    if not upchirp:
        chirp_rate = -chirp_rate
        f0 = f0 + bandwidth

    phase = 2.0 * np.pi * (f0 * t + 0.5 * chirp_rate * t ** 2)
    iq = np.exp(1j * phase).astype(np.complex64)

    meta: Metadata = {
        "signal_class": 0,
        "hop_rate": 0.0, "snr_db": 0.0, "carrier_freq": 0.0, "fs": fs,
        "hop_times": [], "hop_freqs": [], "duration": duration,
        "waveform": "LFM", "bandwidth": bandwidth,
        "chirp_rate": chirp_rate, "upchirp": upchirp,
    }
    return iq, meta


# ─────────────────────────────────────────────────────────────────────────── #
# BPSK-LPI
# ─────────────────────────────────────────────────────────────────────────── #

def generate_bpsk_lpi(
    fs: float = 10e6,
    duration: float = 0.01,
    symbol_rate: float = 1e5,
    carrier_freq: float = 0.0,
    seed: Optional[int] = None,
) -> Tuple[ComplexArray, Metadata]:
    """Generate a BPSK Low-Probability-of-Intercept waveform.

    Adds slow carrier frequency drift (±500 Hz/s) to mimic LPI BPSK.

    Parameters
    ----------
    symbol_rate:
        Symbol rate in symbols/sec.
    carrier_freq:
        Nominal carrier frequency in Hz.
    seed:
        RNG seed.

    Returns
    -------
    iq : ComplexArray  [N,]
    metadata : dict
    """
    rng = np.random.default_rng(seed)
    N = int(np.round(duration * fs))
    t = np.arange(N, dtype=np.float64) / fs
    sps = max(1, int(np.round(fs / symbol_rate)))
    n_symbols = int(np.ceil(N / sps))
    bits = 2 * rng.integers(0, 2, size=n_symbols).astype(np.float32) - 1
    baseband = np.repeat(bits, sps)[:N]

    # Slow carrier drift
    drift_rate = rng.uniform(-500.0, 500.0)
    carrier_phase = 2.0 * np.pi * (carrier_freq * t + 0.5 * drift_rate * t ** 2)
    iq = (baseband * np.exp(1j * carrier_phase)).astype(np.complex64)

    meta: Metadata = {
        "signal_class": 0,
        "hop_rate": 0.0, "snr_db": 0.0, "carrier_freq": carrier_freq, "fs": fs,
        "hop_times": [], "hop_freqs": [], "duration": duration,
        "waveform": "BPSK_LPI", "symbol_rate": symbol_rate, "drift_rate_hz_s": drift_rate,
    }
    return iq, meta


# ─────────────────────────────────────────────────────────────────────────── #
# Hybrid (FH + LFM)
# ─────────────────────────────────────────────────────────────────────────── #

def generate_hybrid(
    fs: float = 10e6,
    duration: float = 0.01,
    hop_rate: float = 500.0,
    freq_min: float = 1e6,
    freq_max: float = 4e6,
    n_channels: int = 16,
    lfm_bandwidth: float = 0.5e6,
    seed: Optional[int] = None,
) -> Tuple[ComplexArray, Metadata]:
    """Generate a Hybrid FH+LFM waveform (FHSS with chirp modulation per hop).

    Each hop contains an LFM sub-chirp within the hop bandwidth.

    Parameters
    ----------
    hop_rate:
        FH hop rate in hops/sec.
    lfm_bandwidth:
        LFM chirp bandwidth within each hop in Hz.
    seed:
        RNG seed.

    Returns
    -------
    iq : ComplexArray  [N,]
    metadata : dict
    """
    rng = np.random.default_rng(seed)
    N = int(np.round(duration * fs))
    t = np.arange(N, dtype=np.float64) / fs
    freq_grid = np.linspace(freq_min, freq_max, n_channels)
    hop_len = max(1, int(np.round(fs / hop_rate)))
    n_hops = int(np.ceil(N / hop_len))

    iq = np.zeros(N, dtype=np.complex64)
    hop_times = []
    hop_freqs = []

    for h in range(n_hops):
        start = h * hop_len
        end = min(start + hop_len, N)
        seg_len = end - start
        seg_t = np.arange(seg_len, dtype=np.float64) / fs
        hop_f = float(rng.choice(freq_grid))
        hop_dur = seg_len / fs
        chirp_rate = lfm_bandwidth / hop_dur if hop_dur > 0 else 0.0
        phase = 2.0 * np.pi * (
            (hop_f - lfm_bandwidth / 2.0) * seg_t + 0.5 * chirp_rate * seg_t ** 2
        )
        iq[start:end] = np.exp(1j * phase).astype(np.complex64)
        hop_times.append(t[start])
        hop_freqs.append(hop_f)

    meta: Metadata = {
        "signal_class": 3,   # Hybrid
        "hop_rate": float(n_hops / duration),
        "snr_db": 0.0, "carrier_freq": 0.0, "fs": fs,
        "hop_times": hop_times, "hop_freqs": hop_freqs, "duration": duration,
        "waveform": "Hybrid_FH_LFM", "lfm_bandwidth": lfm_bandwidth,
    }
    return iq, meta


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    for fn, name in [
        (generate_fhss, "FHSS"),
        (generate_dsss, "DSSS"),
        (generate_lfm, "LFM"),
        (generate_bpsk_lpi, "BPSK_LPI"),
        (generate_hybrid, "Hybrid"),
    ]:
        iq, meta = fn()  # type: ignore[call-arg]
        assert iq.dtype == np.complex64, f"{name}: dtype mismatch"
        assert len(iq) == 100_000, f"{name}: length mismatch {len(iq)}"
        log.info("%s: shape=%s, waveform=%s", name, iq.shape, meta.get("waveform"))
    print("lpi_waveforms.py self-test: OK")
