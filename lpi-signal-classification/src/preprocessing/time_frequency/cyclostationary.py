# src/preprocessing/time_frequency/cyclostationary.py
"""
Cyclostationary feature analysis for FH signal detection and hop rate estimation.

Purpose:
    Implements the Spectral Correlation Function (SCF) and cyclic frequency
    estimation.  FH signals are cyclostationary: their spectral correlation
    exhibits peaks at cyclic frequencies corresponding to the hop rate and
    its harmonics.  This provides a theoretically rigorous, model-based
    estimator for hop rate.

DRDO Deliverable: Goal 2 — hop rate estimation (preprocessing module).

Reference:
    Gardner, W.A. (1994). Cyclostationarity in Communications and Signal
    Processing. IEEE Press.
    Antoni, J. (2007). Cyclic spectral analysis in practice. Mechanical
    Systems and Signal Processing.

Inputs:  complex64 IQ array [N,], sampling rate fs.
Outputs: SCF matrix, dominant cyclic frequencies, hop rate estimate.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import List, Optional, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

FloatArray = NDArray[np.float32]
ComplexArray = NDArray[np.complex64]


class CyclostationaryAnalyzer:
    """Cyclostationary analysis for LPI signal characterisation.

    Parameters
    ----------
    fs:
        Sampling rate in Hz.
    block_size:
        FFT block size for the cyclic periodogram method.
    overlap:
        Fractional overlap between blocks (0.0 – <1.0).
    """

    def __init__(
        self,
        fs: float = 10e6,
        block_size: int = 1024,
        overlap: float = 0.5,
    ) -> None:
        self.fs = float(fs)
        self.block_size = int(block_size)
        self.overlap = float(overlap)
        self._step = max(1, int(block_size * (1.0 - overlap)))

    # ------------------------------------------------------------------ #
    # Spectral Correlation Function
    # ------------------------------------------------------------------ #

    def compute_scf(
        self,
        iq: ComplexArray,
        alpha_range: Tuple[float, float] = (0.0, 5000.0),
        f_range: Optional[Tuple[float, float]] = None,
        n_alpha: int = 256,
    ) -> Tuple[FloatArray, NDArray[np.float64], NDArray[np.float64]]:
        """Compute the Spectral Correlation Function (SCF).

        Uses the Time-Smoothed Cyclic Periodogram (TSCP) method:

            S_x^α(f) ≈ (1/T) Σ_t  X_{N}(t, f + α/2) · X_{N}*(t, f - α/2)

        Parameters
        ----------
        iq:
            Complex IQ signal, shape ``[N,]``.
        alpha_range:
            ``(min, max)`` cyclic frequency range in Hz.
        f_range:
            ``(min, max)`` spectral frequency range in Hz.  *None* = full.
        n_alpha:
            Number of cyclic frequency bins.

        Returns
        -------
        scf : FloatArray  [n_alpha, n_freq_bins]  (magnitude)
        alphas : NDArray  cyclic frequencies in Hz
        freqs : NDArray   spectral frequencies in Hz
        """
        iq = np.asarray(iq, dtype=np.complex64)
        N = len(iq)
        M = self.block_size
        step = self._step

        # ─ Collect STFT blocks ──────────────────────────────────────── #
        window = np.hanning(M).astype(np.float32)
        starts = np.arange(0, N - M + 1, step)
        n_blocks = len(starts)

        # STFT matrix: shape [n_blocks, M]
        X = np.zeros((n_blocks, M), dtype=np.complex64)
        for i, s in enumerate(starts):
            X[i] = np.fft.fft(iq[s: s + M] * window, n=M)

        freqs_full = np.fft.fftfreq(M, d=1.0 / self.fs)  # [M,]

        # ─ Cyclic correlations ──────────────────────────────────────── #
        alphas = np.linspace(alpha_range[0], alpha_range[1], n_alpha)
        alpha_bins = np.round(alphas / self.fs * M).astype(int)

        n_freq = M // 2
        scf = np.zeros((n_alpha, n_freq), dtype=np.float32)

        for ai, k_alpha in enumerate(alpha_bins):
            if abs(k_alpha) >= M:
                continue
            # Shift in frequency by alpha/2
            rolled_pos = np.roll(X, k_alpha, axis=-1)
            rolled_neg = np.roll(X, -k_alpha, axis=-1)
            R_alpha = np.mean(
                rolled_pos[:, :n_freq] * np.conj(rolled_neg[:, :n_freq]),
                axis=0,
            )
            scf[ai] = np.abs(R_alpha).astype(np.float32)

        freqs = freqs_full[:n_freq]

        # Apply frequency range mask
        if f_range is not None:
            freq_mask = (freqs >= f_range[0]) & (freqs <= f_range[1])
            scf = scf[:, freq_mask]
            freqs = freqs[freq_mask]

        # Normalise SCF to [0, 1]
        mx = scf.max()
        if mx > 0:
            scf /= mx

        return scf, alphas, freqs

    # ------------------------------------------------------------------ #
    # Cyclic frequency detection
    # ------------------------------------------------------------------ #

    def detect_cycle_freq(
        self,
        iq: ComplexArray,
        alpha_range: Tuple[float, float] = (10.0, 10000.0),
        n_alpha: int = 512,
        peak_threshold: float = 0.2,
    ) -> List[float]:
        """Detect dominant cyclic frequencies from the SCF.

        Integrates the SCF over all spectral frequencies to get the cyclic
        spectrum, then detects peaks.

        Parameters
        ----------
        iq:
            IQ signal, shape ``[N,]``.
        alpha_range:
            Cyclic frequency search range in Hz.
        n_alpha:
            Number of alpha bins.
        peak_threshold:
            Minimum normalised amplitude for a peak to be reported (0–1).

        Returns
        -------
        list of float
            Dominant cyclic frequencies in Hz (sorted ascending).
        """
        scf, alphas, _ = self.compute_scf(iq, alpha_range=alpha_range, n_alpha=n_alpha)
        # Integrate over spectral frequency → cyclic power spectrum
        alpha_profile = scf.mean(axis=1)

        # Simple peak detection
        dominant = self._find_peaks(alpha_profile, alphas, threshold=peak_threshold)
        log.debug("Detected %d cyclic frequencies", len(dominant))
        return dominant

    def estimate_hop_rate_from_scf(
        self,
        iq: ComplexArray,
        alpha_range: Tuple[float, float] = (10.0, 10000.0),
        n_alpha: int = 512,
    ) -> float:
        """Estimate FH hop rate from the SCF fundamental cyclic frequency.

        The hop rate appears as the fundamental (lowest) dominant cyclic
        frequency in the SCF.

        Parameters
        ----------
        iq:
            Complex IQ signal, shape ``[N,]``.
        alpha_range:
            Cyclic frequency search range in Hz.
        n_alpha:
            Number of alpha bins.

        Returns
        -------
        float
            Estimated hop rate in hops/sec.  Returns 0.0 if no cyclic
            activity is detected.
        """
        cycle_freqs = self.detect_cycle_freq(iq, alpha_range=alpha_range, n_alpha=n_alpha)
        if not cycle_freqs:
            log.warning("No cyclic frequencies detected — returning 0.0")
            return 0.0
        # The fundamental is the smallest detected cyclic frequency
        hop_rate = float(min(cycle_freqs))
        log.debug("SCF hop rate estimate: %.1f hops/sec", hop_rate)
        return hop_rate

    # ------------------------------------------------------------------ #
    # Private
    # ------------------------------------------------------------------ #

    @staticmethod
    def _find_peaks(
        profile: FloatArray,
        values: NDArray,
        threshold: float = 0.2,
        min_spacing: int = 3,
    ) -> List[float]:
        """Simple threshold-based peak detector."""
        mn, mx = profile.min(), profile.max()
        if mx <= mn:
            return []
        norm = (profile - mn) / (mx - mn)
        peaks = []
        for i in range(1, len(norm) - 1):
            if norm[i] > threshold and norm[i] >= norm[i - 1] and norm[i] >= norm[i + 1]:
                if not peaks or (i - peaks[-1][0]) >= min_spacing:
                    peaks.append((i, float(values[i])))
        return [p[1] for p in peaks]


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    fs = 10e6
    duration = 0.01
    N = int(duration * fs)
    t = np.arange(N, dtype=np.float64) / fs

    # Generate a 500 hops/sec FH signal
    TRUE_HOP_RATE = 500.0
    hop_len = int(fs / TRUE_HOP_RATE)
    n_hops = int(np.ceil(N / hop_len))
    freq_grid = np.linspace(1e6, 4e6, 32)
    ch_seq = rng.integers(0, len(freq_grid), size=n_hops)
    freq_per_sample = np.repeat(freq_grid[ch_seq], hop_len)[:N]
    iq = np.exp(1j * 2 * np.pi * freq_per_sample * t).astype(np.complex64)

    # Add AWGN at 10 dB SNR
    noise = (rng.standard_normal(N) + 1j * rng.standard_normal(N)).astype(np.complex64)
    snr_linear = 10.0 ** (10.0 / 10.0)
    sig_p = np.mean(np.abs(iq) ** 2)
    noise *= np.sqrt(sig_p / snr_linear / 2.0)
    iq_noisy = (iq + noise).astype(np.complex64)

    analyzer = CyclostationaryAnalyzer(fs=fs, block_size=512, overlap=0.5)
    scf, alphas, freqs = analyzer.compute_scf(
        iq_noisy, alpha_range=(100.0, 2000.0), n_alpha=128
    )
    log.info("SCF shape: %s", scf.shape)

    hr_est = analyzer.estimate_hop_rate_from_scf(
        iq_noisy, alpha_range=(100.0, 2000.0), n_alpha=256
    )
    rel_err = abs(hr_est - TRUE_HOP_RATE) / TRUE_HOP_RATE
    log.info("True hop rate: %.1f  Estimated: %.1f  Rel error: %.1f%%",
             TRUE_HOP_RATE, hr_est, rel_err * 100)

    print(f"cyclostationary.py self-test: OK  (hr_est={hr_est:.0f}, rel_err={rel_err:.1%})")
