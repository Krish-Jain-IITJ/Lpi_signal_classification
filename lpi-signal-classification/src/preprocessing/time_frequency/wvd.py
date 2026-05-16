# src/preprocessing/time_frequency/wvd.py
"""
Wigner-Ville Distribution (WVD) and Pseudo-WVD (PWVD) computation.

Purpose:
    Computes the Pseudo Wigner-Ville Distribution with smoothing to reduce
    cross-term interference.  Provides real-valued power WVD and cross-WVD
    for multi-component signal analysis.  Used for instantaneous frequency
    ridge extraction and hop rate estimation.

DRDO Deliverable: Goal 2 — hop rate estimation (preprocessing/time-frequency).

Reference:
    Cohen, L. (1995). Time-Frequency Analysis. Prentice Hall.
    Boashash, B. (2015). Time-Frequency Signal Analysis and Processing.

Inputs:  complex64 IQ array [N,].
Outputs: real float32 TF matrix [F, T].
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window
from typing import Optional

from src.utils.logger import get_logger

log = get_logger(__name__)

FloatArray = NDArray[np.float32]
ComplexArray = NDArray[np.complex64]


class WVDTransform:
    """Compute the Pseudo Wigner-Ville Distribution.

    Parameters
    ----------
    n_fft:
        FFT size (determines frequency resolution).
    window_len:
        Length of the smoothing window applied in the lag domain to
        suppress cross-terms (Pseudo-WVD).  Must be odd; defaults to
        ``n_fft // 4 | 1`` (odd).
    window_type:
        Window function type for the lag-domain smoothing window.
    n_time_frames:
        Number of time frames to compute (sub-sampled from ``[0, N-1]``).
        Defaults to ``N`` (full resolution — can be slow for large N).
    """

    def __init__(
        self,
        n_fft: int = 256,
        window_len: Optional[int] = None,
        window_type: str = "hann",
        n_time_frames: Optional[int] = None,
    ) -> None:
        self.n_fft = n_fft
        raw_wl = window_len if window_len is not None else max(3, (n_fft // 4) | 1)
        self.window_len = raw_wl if raw_wl % 2 == 1 else raw_wl + 1
        self.window_type = window_type
        self.n_time_frames = n_time_frames

        self._h: NDArray[np.float64] = get_window(
            self.window_type, self.window_len, fftbins=False
        )
        self._h /= self._h.sum()   # normalise

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def compute(self, iq: ComplexArray) -> FloatArray:
        """Compute the Pseudo-WVD of a complex IQ signal.

        Parameters
        ----------
        iq:
            Complex IQ array, shape ``[N,]``.

        Returns
        -------
        FloatArray
            Power PWVD, shape ``[n_fft // 2, T]``, real-valued and
            normalised to ``[0, 1]``.
        """
        iq = np.asarray(iq, dtype=np.complex64)
        N = len(iq)
        half_h = self.window_len // 2

        n_frames = self.n_time_frames if self.n_time_frames is not None else N
        time_indices = np.linspace(0, N - 1, n_frames, dtype=int)

        F = self.n_fft // 2
        tfr = np.zeros((self.n_fft, n_frames), dtype=np.float64)

        for fi, t in enumerate(time_indices):
            # Compute instantaneous correlation in the lag domain
            lag_max = min(half_h, t, N - 1 - t)
            lags = np.arange(-lag_max, lag_max + 1)
            # Apply smoothing window
            win_slice = self._h[half_h - lag_max: half_h + lag_max + 1]
            R = iq[t + lags] * np.conj(iq[t - lags]) * win_slice.astype(np.complex64)

            # Zero-pad to n_fft and FFT
            kernel = np.zeros(self.n_fft, dtype=np.complex64)
            kernel[: len(lags)] = R
            kernel = np.roll(kernel, -lag_max)
            tfr[:, fi] = np.real(np.fft.fft(kernel))

        # Keep positive frequencies
        pwvd = tfr[:F, :]

        # Set negative values to zero (power distribution)
        pwvd = np.maximum(pwvd, 0.0)

        # Normalise
        mx = pwvd.max()
        if mx > 0:
            pwvd /= mx
        return pwvd.astype(np.float32)

    def compute_cross_wvd(
        self,
        iq1: ComplexArray,
        iq2: ComplexArray,
    ) -> FloatArray:
        """Compute the Cross Wigner-Ville Distribution between two signals.

        Useful for detecting signal components that are correlated between
        two antenna channels.

        Parameters
        ----------
        iq1, iq2:
            Two complex IQ arrays, same shape ``[N,]``.

        Returns
        -------
        FloatArray
            Real part of the cross-WVD, shape ``[n_fft // 2, T]``.
        """
        iq1 = np.asarray(iq1, dtype=np.complex64)
        iq2 = np.asarray(iq2, dtype=np.complex64)
        assert len(iq1) == len(iq2), "iq1 and iq2 must have the same length"
        N = len(iq1)
        half_h = self.window_len // 2
        n_frames = self.n_time_frames if self.n_time_frames is not None else N
        time_indices = np.linspace(0, N - 1, n_frames, dtype=int)

        F = self.n_fft // 2
        tfr = np.zeros((self.n_fft, n_frames), dtype=np.float64)

        for fi, t in enumerate(time_indices):
            lag_max = min(half_h, t, N - 1 - t)
            lags = np.arange(-lag_max, lag_max + 1)
            win_slice = self._h[half_h - lag_max: half_h + lag_max + 1]
            R = iq1[t + lags] * np.conj(iq2[t - lags]) * win_slice.astype(np.complex64)

            kernel = np.zeros(self.n_fft, dtype=np.complex64)
            kernel[: len(lags)] = R
            kernel = np.roll(kernel, -lag_max)
            tfr[:, fi] = np.real(np.fft.fft(kernel))

        pwvd = tfr[:F, :].astype(np.float32)
        mx = np.abs(pwvd).max()
        if mx > 0:
            pwvd /= mx
        return pwvd


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 512   # use short signal for speed in self-test
    t = np.arange(N, dtype=np.float32) / 10e6
    # Two-component LFM chirp
    iq = (
        np.exp(1j * 2 * np.pi * (0.5e6 * t + 0.5 * 1e11 * t**2)) +
        np.exp(1j * 2 * np.pi * (2e6 * t))
    ).astype(np.complex64)

    wvd = WVDTransform(n_fft=64, window_len=31, n_time_frames=64)
    tfr = wvd.compute(iq)
    log.info("PWVD shape: %s, range: [%.3f, %.3f]", tfr.shape, tfr.min(), tfr.max())
    assert tfr.shape == (32, 64)
    assert tfr.min() >= 0.0 and tfr.max() <= 1.0 + 1e-6

    xwvd = wvd.compute_cross_wvd(iq, iq)
    assert xwvd.shape == tfr.shape

    print("wvd.py self-test: OK")
