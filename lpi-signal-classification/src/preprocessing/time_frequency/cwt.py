# src/preprocessing/time_frequency/cwt.py
"""
Continuous Wavelet Transform (CWT) scalogram computation.

Purpose:
    Computes complex Morlet CWT scalograms using PyWavelets, providing
    time-scale (time-frequency) representations suitable for detecting
    transient FH hop events in LPI signals.

DRDO Deliverable: Goal 2 — hop rate estimation (preprocessing/time-frequency).

Inputs:  complex64 IQ array [N,].
Outputs: float32 scalogram [n_scales, T].
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Optional, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

FloatArray = NDArray[np.float32]
ComplexArray = NDArray[np.complex64]


class CWTTransform:
    """Compute CWT scalograms using the Morlet (or other) wavelet.

    Parameters
    ----------
    scales:
        Array of scale values.  If *None*, ``n_scales`` log-spaced scales
        between ``scale_min`` and ``scale_max`` are used.
    wavelet:
        Wavelet name string (PyWavelets ``pywt.ContinuousWavelet`` names,
        e.g. ``"morl"``, ``"cmor1.5-1.0"``, ``"mexh"``).
    sampling_period:
        Inverse of the sampling rate ``1/fs``.  Used for frequency axis.
    n_scales:
        Number of scales when *scales* is *None*.
    scale_min:
        Minimum scale value.
    scale_max:
        Maximum scale value.
    """

    def __init__(
        self,
        scales: Optional[NDArray] = None,
        wavelet: str = "morl",
        sampling_period: float = 1.0 / 10e6,
        n_scales: int = 64,
        scale_min: float = 1.0,
        scale_max: float = 128.0,
    ) -> None:
        self.wavelet = wavelet
        self.sampling_period = float(sampling_period)

        if scales is not None:
            self.scales = np.asarray(scales, dtype=np.float64)
        else:
            self.scales = np.logspace(
                np.log10(scale_min), np.log10(scale_max), n_scales
            )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def compute(self, iq: ComplexArray) -> FloatArray:
        """Compute the CWT scalogram of an IQ signal.

        Parameters
        ----------
        iq:
            Complex IQ array, shape ``[N,]``.  The real part is used for
            standard wavelet analysis; pass the analytic signal directly if
            the wavelet is complex (e.g., Morlet).

        Returns
        -------
        FloatArray
            Scalogram (power), shape ``[n_scales, N]``, normalised to
            ``[0, 1]``.
        """
        try:
            import pywt
        except ImportError as exc:
            raise ImportError(
                "PyWavelets required for CWT: pip install PyWavelets"
            ) from exc

        iq = np.asarray(iq, dtype=np.complex64)
        signal = iq.real.astype(np.float64)

        coeffs, _ = pywt.cwt(
            signal,
            self.scales,
            self.wavelet,
            sampling_period=self.sampling_period,
        )
        scalogram = np.abs(coeffs).astype(np.float32) ** 2  # power

        # Normalise
        mx = scalogram.max()
        if mx > 0:
            scalogram /= mx
        return scalogram

    def scales_to_freqs(self, scales: Optional[NDArray] = None) -> NDArray[np.float64]:
        """Convert scale array to approximate centre frequencies in Hz.

        Uses the relationship ``f ≈ f_c / (scale * sampling_period)``
        where ``f_c`` is the wavelet centre frequency.

        Parameters
        ----------
        scales:
            Scale array to convert.  Defaults to ``self.scales``.

        Returns
        -------
        NDArray[np.float64]
            Centre frequencies in Hz.
        """
        try:
            import pywt
        except ImportError as exc:
            raise ImportError(
                "PyWavelets required: pip install PyWavelets"
            ) from exc

        s = self.scales if scales is None else np.asarray(scales, dtype=np.float64)
        wt = pywt.ContinuousWavelet(self.wavelet)
        fc = pywt.central_frequency(wt)
        freqs = fc / (s * self.sampling_period)
        return freqs

    def compute_batch(self, iqs: ComplexArray) -> FloatArray:
        """Compute scalograms for a batch of IQ signals.

        Parameters
        ----------
        iqs:
            Complex IQ array, shape ``[B, N]``.

        Returns
        -------
        FloatArray
            Scalograms, shape ``[B, n_scales, N]``.
        """
        iqs = np.asarray(iqs, dtype=np.complex64)
        if iqs.ndim == 1:
            return self.compute(iqs)[np.newaxis]
        return np.stack([self.compute(iq) for iq in iqs], axis=0)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    try:
        import pywt
        HAS_PYWT = True
    except ImportError:
        HAS_PYWT = False
        log.warning("PyWavelets not installed — CWT self-test skipped.")

    if HAS_PYWT:
        rng = np.random.default_rng(42)
        fs = 10e6
        N = 1024
        t = np.arange(N, dtype=np.float32) / fs
        iq = np.exp(1j * 2 * np.pi * 1e6 * t).astype(np.complex64)

        cwt = CWTTransform(
            wavelet="morl",
            sampling_period=1.0 / fs,
            n_scales=32,
            scale_min=1.0,
            scale_max=64.0,
        )
        scalogram = cwt.compute(iq)
        log.info("Scalogram shape: %s, range: [%.3f, %.3f]", scalogram.shape, scalogram.min(), scalogram.max())
        assert scalogram.shape == (32, N)
        assert scalogram.min() >= 0.0 and scalogram.max() <= 1.0 + 1e-6

        freqs = cwt.scales_to_freqs()
        log.info("Frequency range: %.1f Hz – %.1f Hz", freqs.min(), freqs.max())

        print("cwt.py self-test: OK")
    else:
        print("cwt.py self-test: SKIPPED (PyWavelets not installed)")
