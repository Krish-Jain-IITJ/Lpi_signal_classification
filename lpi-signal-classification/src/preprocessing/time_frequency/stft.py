# src/preprocessing/time_frequency/stft.py
"""
Short-Time Fourier Transform (STFT) spectrogram computation.

Purpose:
    Converts complex IQ signals to magnitude (or log-magnitude) spectrograms
    for use as CNN/Transformer inputs.  Supports single and batch modes.

DRDO Deliverable: Goal 1 & 2 — preprocessing pipeline.

Inputs:  complex64 IQ array [N,] or [B, N].
Outputs: float32 spectrogram [F, T] or [B, F, T], normalised to [0, 1].
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window

from src.utils.logger import get_logger

log = get_logger(__name__)

FloatArray = NDArray[np.float32]
ComplexArray = NDArray[np.complex64]


class STFTTransform:
    """Compute STFT-based spectrograms from IQ signals.

    Parameters
    ----------
    n_fft:
        FFT size.
    hop_length:
        Number of samples between successive frames.
    win_length:
        Window length (defaults to *n_fft*).
    window:
        Window type string accepted by :func:`scipy.signal.get_window`.
    log_magnitude:
        If *True*, output is ``20*log10(magnitude + eps)`` (dB), then
        normalised to [0, 1].  If *False*, linear magnitude normalised to
        [0, 1].
    eps:
        Small constant to prevent log(0).
    """

    def __init__(
        self,
        n_fft: int = 256,
        hop_length: int = 64,
        win_length: Optional[int] = None,
        window: str = "hann",
        log_magnitude: bool = True,
        eps: float = 1e-9,
    ) -> None:
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length if win_length is not None else n_fft
        self.window = window
        self.log_magnitude = log_magnitude
        self.eps = eps

        # Pre-compute window array
        self._win: NDArray[np.float64] = get_window(self.window, self.win_length, fftbins=True)
        if self.win_length < self.n_fft:
            pad = (self.n_fft - self.win_length) // 2
            self._win = np.pad(self._win, (pad, self.n_fft - self.win_length - pad))

    # ------------------------------------------------------------------ #
    # Core compute methods
    # ------------------------------------------------------------------ #

    def compute(self, iq: ComplexArray) -> FloatArray:
        """Compute spectrogram for a single IQ signal.

        Parameters
        ----------
        iq:
            Complex IQ array, shape ``[N,]``.

        Returns
        -------
        FloatArray
            Spectrogram, shape ``[F, T]`` with ``F = n_fft // 2 + 1``,
            normalised to ``[0, 1]``.
        """
        iq = np.asarray(iq, dtype=np.complex64)
        spec = self._stft(iq)
        return self._postprocess(spec)

    def compute_batch(self, iqs: ComplexArray) -> FloatArray:
        """Compute spectrograms for a batch of IQ signals.

        Parameters
        ----------
        iqs:
            Complex IQ array, shape ``[B, N]``.

        Returns
        -------
        FloatArray
            Spectrograms, shape ``[B, F, T]``.
        """
        iqs = np.asarray(iqs, dtype=np.complex64)
        if iqs.ndim == 1:
            return self.compute(iqs)[np.newaxis]
        return np.stack([self.compute(iq) for iq in iqs], axis=0)

    # ------------------------------------------------------------------ #
    # Visualisation
    # ------------------------------------------------------------------ #

    def plot(
        self,
        spectrogram: FloatArray,
        fs: float = 10e6,
        title: str = "STFT Spectrogram",
        save_path: Optional[str] = None,
    ) -> None:
        """Visualise a spectrogram using matplotlib.

        Parameters
        ----------
        spectrogram:
            2D float array ``[F, T]``.
        fs:
            Sampling rate for axis labelling.
        title:
            Plot title.
        save_path:
            If provided, save figure to this path instead of displaying.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            log.warning("matplotlib not installed — cannot plot spectrogram.")
            return

        F, T = spectrogram.shape
        freqs = np.linspace(-fs / 2, fs / 2, F) / 1e6  # MHz
        times = np.arange(T) * self.hop_length / fs * 1e3  # ms

        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.pcolormesh(times, freqs, spectrogram, shading="auto", cmap="viridis")
        plt.colorbar(im, ax=ax, label="Normalised magnitude")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Frequency (MHz)")
        ax.set_title(title)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            log.info("Spectrogram saved: %s", save_path)
        else:
            plt.show()
        plt.close(fig)

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _stft(self, iq: ComplexArray) -> NDArray[np.complex64]:
        """Vectorised STFT using strided-view frame extraction.
        Computes STFT on real and imaginary parts separately and returns
        complex spectrum = rfft(I) + j*rfft(Q).
        """
        iq = np.asarray(iq, dtype=np.complex64)
        N = len(iq)

        def _stft_real(sig: np.ndarray) -> np.ndarray:
            sig = sig.astype(np.float32)
            n_f = 1 + (N - self.n_fft) // self.hop_length
            if n_f <= 0:
                sig = np.pad(sig, (0, self.n_fft - N)); n_f = 1
            shape = (n_f, self.n_fft)
            strides = (sig.strides[0] * self.hop_length, sig.strides[0])
            frames = np.lib.stride_tricks.as_strided(sig, shape=shape, strides=strides)
            windowed = frames * self._win.astype(np.float32)
            return np.fft.rfft(windowed, n=self.n_fft, axis=-1).T  # [F, T]

        spec_I = _stft_real(iq.real)
        spec_Q = _stft_real(iq.imag)
        return (spec_I + 1j * spec_Q).astype(np.complex64)

    def _postprocess(self, spec: NDArray[np.complex64]) -> FloatArray:
        magnitude = np.abs(spec).astype(np.float32)
        if self.log_magnitude:
            magnitude = 20.0 * np.log10(magnitude + self.eps)
        # Normalise to [0, 1]
        mn, mx = magnitude.min(), magnitude.max()
        if mx > mn:
            magnitude = (magnitude - mn) / (mx - mn)
        else:
            magnitude = np.zeros_like(magnitude)
        return magnitude


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 100_000
    iq = (rng.standard_normal(N) + 1j * rng.standard_normal(N)).astype(np.complex64)

    stft = STFTTransform(n_fft=256, hop_length=64, log_magnitude=True)
    spec = stft.compute(iq)
    log.info("Single spectrogram shape: %s, range: [%.3f, %.3f]", spec.shape, spec.min(), spec.max())
    assert spec.ndim == 2
    assert spec.min() >= 0.0 and spec.max() <= 1.0 + 1e-6, "Normalisation failed"

    batch = rng.standard_normal((4, N)).astype(np.float32) + \
            1j * rng.standard_normal((4, N)).astype(np.float32)
    batch = batch.astype(np.complex64)
    specs = stft.compute_batch(batch)
    log.info("Batch spectrogram shape: %s", specs.shape)
    assert specs.shape[0] == 4

    print("stft.py self-test: OK")
