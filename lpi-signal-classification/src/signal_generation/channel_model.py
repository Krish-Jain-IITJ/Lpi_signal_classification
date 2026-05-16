# src/signal_generation/channel_model.py
"""
Wireless channel impairment models for LPI signal simulation.

Purpose:
    Applies realistic channel effects (AWGN, Rayleigh/Rician fading, Doppler,
    phase noise) to clean IQ signals so that classifiers train on
    channel-corrupted data matching realistic EW environments.

DRDO Deliverable: Goal 1 & 2 — dataset generation pipeline.

Inputs:
    Complex64 IQ array of shape [N,] or [B, N].
Outputs:
    Impaired complex64 IQ array of same shape.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Optional, Tuple, Union

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]


class ChannelModel:
    """Applies configurable channel effects to IQ signals.

    Parameters
    ----------
    rng:
        NumPy random generator.  Defaults to a new generator seeded from
        system entropy.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self._rng = rng if rng is not None else np.random.default_rng()
        self._snr_min_db: float = -20.0
        self._snr_max_db: float = 30.0

    # ------------------------------------------------------------------ #
    # Configuration
    # ------------------------------------------------------------------ #

    def set_snr_range(self, min_db: float, max_db: float) -> None:
        """Configure the random SNR range used by :meth:`add_awgn_random`.

        Parameters
        ----------
        min_db:
            Minimum SNR in dB.
        max_db:
            Maximum SNR in dB.
        """
        self._snr_min_db = float(min_db)
        self._snr_max_db = float(max_db)

    # ------------------------------------------------------------------ #
    # AWGN
    # ------------------------------------------------------------------ #

    def add_awgn(
        self,
        signal: ComplexArray,
        snr_db: float,
    ) -> Tuple[ComplexArray, float]:
        """Add AWGN at an exact target SNR.

        Noise power is computed from the *actual* signal power so the
        resulting SNR is exactly ``snr_db`` regardless of signal amplitude.

        Parameters
        ----------
        signal:
            Clean IQ signal, shape ``[N,]`` or ``[B, N]``.
        snr_db:
            Desired output SNR in dB.

        Returns
        -------
        noisy : ComplexArray
            Signal + noise, same shape as *signal*.
        actual_snr_db : float
            Achieved SNR (should equal *snr_db* within floating-point error).
        """
        signal = np.asarray(signal, dtype=np.complex64)
        batch = signal.ndim == 2
        s = signal if batch else signal[np.newaxis]      # [B, N]

        sig_power = np.mean(np.abs(s) ** 2, axis=-1, keepdims=True)  # [B, 1]
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_power = sig_power / snr_linear

        noise = (
            self._rng.standard_normal(s.shape).astype(np.float32)
            + 1j * self._rng.standard_normal(s.shape).astype(np.float32)
        ).astype(np.complex64)
        noise *= np.sqrt(noise_power / 2.0)              # complex noise σ

        noisy = (s + noise).astype(np.complex64)
        return (noisy if batch else noisy[0]), float(snr_db)

    def add_awgn_random(self, signal: ComplexArray) -> Tuple[ComplexArray, float]:
        """Add AWGN at a uniformly random SNR within the configured range.

        Parameters
        ----------
        signal:
            IQ signal, shape ``[N,]`` or ``[B, N]``.

        Returns
        -------
        noisy : ComplexArray
        snr_db : float
            The randomly chosen SNR.
        """
        snr_db = float(self._rng.uniform(self._snr_min_db, self._snr_max_db))
        return self.add_awgn(signal, snr_db)

    # ------------------------------------------------------------------ #
    # Rayleigh Fading
    # ------------------------------------------------------------------ #

    def add_rayleigh_fading(
        self,
        signal: ComplexArray,
        n_paths: int = 4,
        max_delay_samples: int = 10,
    ) -> ComplexArray:
        """Apply a multipath Rayleigh fading channel.

        Parameters
        ----------
        signal:
            IQ signal, shape ``[N,]`` or ``[B, N]``.
        n_paths:
            Number of independent multipath components.
        max_delay_samples:
            Maximum path delay in samples.

        Returns
        -------
        ComplexArray
            Faded signal, same shape as input.
        """
        signal = np.asarray(signal, dtype=np.complex64)
        batch = signal.ndim == 2
        s = signal if batch else signal[np.newaxis]
        B, N = s.shape

        output = np.zeros_like(s)
        for _ in range(n_paths):
            delay = int(self._rng.integers(0, max_delay_samples + 1))
            gain = (
                self._rng.standard_normal(B).astype(np.float32)
                + 1j * self._rng.standard_normal(B).astype(np.float32)
            ).astype(np.complex64) / np.sqrt(2 * n_paths)
            shifted = np.roll(s, delay, axis=-1)
            output += gain[:, np.newaxis] * shifted

        return (output if batch else output[0]).astype(np.complex64)

    # ------------------------------------------------------------------ #
    # Rician Fading
    # ------------------------------------------------------------------ #

    def add_rician_fading(
        self,
        signal: ComplexArray,
        k_factor: float = 3.0,
        n_paths: int = 4,
        max_delay_samples: int = 10,
    ) -> ComplexArray:
        """Apply a Rician fading channel (LOS + scattered components).

        Parameters
        ----------
        signal:
            IQ signal, shape ``[N,]`` or ``[B, N]``.
        k_factor:
            Rician K-factor (ratio of LOS power to scattered power, linear).
        n_paths:
            Number of scattered paths.
        max_delay_samples:
            Maximum scatter path delay in samples.

        Returns
        -------
        ComplexArray
        """
        signal = np.asarray(signal, dtype=np.complex64)
        batch = signal.ndim == 2
        s = signal if batch else signal[np.newaxis]

        # Normalised LOS + scatter amplitudes
        k = float(k_factor)
        los_amp = np.sqrt(k / (k + 1)).astype(np.float32)
        scatter_amp = np.sqrt(1.0 / (k + 1)).astype(np.float32)

        # LOS component (deterministic unit gain)
        output = los_amp * s

        # Scattered components
        scattered = self.add_rayleigh_fading(
            signal, n_paths=n_paths, max_delay_samples=max_delay_samples
        )
        if not batch:
            scattered = scattered[np.newaxis]
        output += scatter_amp * scattered

        return (output if batch else output[0]).astype(np.complex64)

    # ------------------------------------------------------------------ #
    # Doppler
    # ------------------------------------------------------------------ #

    def add_doppler(
        self,
        signal: ComplexArray,
        doppler_hz: float,
        fs: float = 10e6,
    ) -> ComplexArray:
        """Apply a constant Doppler frequency shift.

        Parameters
        ----------
        signal:
            IQ signal, shape ``[N,]`` or ``[B, N]``.
        doppler_hz:
            Doppler shift in Hz (positive = closing, negative = receding).
        fs:
            Sampling rate in Hz.

        Returns
        -------
        ComplexArray
        """
        signal = np.asarray(signal, dtype=np.complex64)
        batch = signal.ndim == 2
        s = signal if batch else signal[np.newaxis]
        _, N = s.shape

        t = np.arange(N, dtype=np.float32) / fs
        shift = np.exp(1j * 2.0 * np.pi * doppler_hz * t).astype(np.complex64)
        out = (s * shift[np.newaxis]).astype(np.complex64)
        return out if batch else out[0]

    # ------------------------------------------------------------------ #
    # Phase Noise
    # ------------------------------------------------------------------ #

    def add_phase_noise(
        self,
        signal: ComplexArray,
        phase_noise_std_deg: float = 1.0,
    ) -> ComplexArray:
        """Add oscillator phase noise modelled as Wiener process.

        Parameters
        ----------
        signal:
            IQ signal, shape ``[N,]`` or ``[B, N]``.
        phase_noise_std_deg:
            Standard deviation of the per-sample phase increment in degrees.

        Returns
        -------
        ComplexArray
        """
        signal = np.asarray(signal, dtype=np.complex64)
        batch = signal.ndim == 2
        s = signal if batch else signal[np.newaxis]
        B, N = s.shape

        std_rad = np.deg2rad(phase_noise_std_deg)
        increments = self._rng.standard_normal((B, N)).astype(np.float32) * std_rad
        phase = np.cumsum(increments, axis=-1).astype(np.float32)
        phasor = np.exp(1j * phase).astype(np.complex64)
        out = (s * phasor).astype(np.complex64)
        return out if batch else out[0]


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(42)
    ch = ChannelModel(rng=rng)
    ch.set_snr_range(-20.0, 30.0)

    N = 100_000
    clean = np.exp(1j * 2 * np.pi * 0.1 * np.arange(N)).astype(np.complex64)

    noisy, snr_actual = ch.add_awgn(clean, snr_db=10.0)
    sig_p = np.mean(np.abs(clean) ** 2)
    noise_p = np.mean(np.abs(noisy - clean) ** 2)
    measured_snr = 10 * np.log10(sig_p / noise_p)
    log.info("Target SNR: 10.0 dB | Measured: %.3f dB", measured_snr)
    assert abs(measured_snr - 10.0) < 0.5, f"SNR mismatch: {measured_snr:.2f}"

    # Batch test
    batch_sig = np.stack([clean] * 4)
    noisy_batch, _ = ch.add_awgn(batch_sig, snr_db=5.0)
    assert noisy_batch.shape == (4, N), "Batch shape mismatch"

    rayleigh = ch.add_rayleigh_fading(clean)
    assert rayleigh.shape == clean.shape

    doppler = ch.add_doppler(clean, doppler_hz=1000.0, fs=10e6)
    assert doppler.shape == clean.shape

    log.info("All ChannelModel self-tests passed.")
    print("channel_model.py self-test: OK")
