# src/signal_generation/burst_generator.py
"""
Burst signal generator supporting OOK, BPSK, FSK and LFM modulations.

Purpose:
    Synthesises burst-mode LPI signals with realistic on/off envelopes,
    rise/fall shaping, and configurable modulation for dataset generation.

DRDO Deliverable: Goal 1 — dataset generation (signal_generation module).

Inputs:
    Parametric: burst_duration, burst_interval, carrier_freq, fs, modulation.
Outputs:
    complex64 IQ array + metadata dict.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Literal, Optional, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
Metadata = Dict
Modulation = Literal["OOK", "BPSK", "FSK", "LFM"]


class BurstGenerator:
    """Generates burst-mode LPI waveforms.

    Parameters
    ----------
    fs:
        Sampling rate in Hz.
    carrier_freq:
        Carrier frequency in Hz (baseband if 0).
    burst_duration:
        Duration of each burst in seconds.
    burst_interval:
        Period between burst starts in seconds (burst + off-time).
    modulation:
        Modulation type: ``"OOK"``, ``"BPSK"``, ``"FSK"``, or ``"LFM"``.
    rise_fall_samples:
        Number of samples for raised-cosine rise/fall shaping.
    total_duration:
        Total signal duration in seconds.
    rng:
        NumPy random generator.
    """

    LABEL_BURST = 0

    def __init__(
        self,
        fs: float = 10e6,
        carrier_freq: float = 0.0,
        burst_duration: float = 1e-4,
        burst_interval: float = 5e-4,
        modulation: Modulation = "BPSK",
        rise_fall_samples: int = 32,
        total_duration: float = 0.01,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.fs = float(fs)
        self.carrier_freq = float(carrier_freq)
        self.burst_duration = float(burst_duration)
        self.burst_interval = float(burst_interval)
        self.modulation = modulation
        self.rise_fall_samples = int(rise_fall_samples)
        self.total_duration = float(total_duration)
        self._rng = rng if rng is not None else np.random.default_rng()
        self._n_samples = int(np.round(self.total_duration * self.fs))
        self._burst_len = max(1, int(np.round(self.burst_duration * self.fs)))
        self._interval_len = max(self._burst_len, int(np.round(self.burst_interval * self.fs)))

    # ------------------------------------------------------------------ #
    # Public generation methods
    # ------------------------------------------------------------------ #

    def generate(
        self,
        modulation: Optional[Modulation] = None,
        symbol_rate: float = 1e5,
        fsk_deviation: float = 2e5,
        lfm_bandwidth: float = 1e6,
    ) -> Tuple[ComplexArray, Metadata]:
        """Generate a burst signal with the configured or override modulation.

        Parameters
        ----------
        modulation:
            Override instance modulation if provided.
        symbol_rate:
            Symbol rate in symbols/sec (BPSK / FSK).
        fsk_deviation:
            FSK frequency deviation in Hz.
        lfm_bandwidth:
            LFM chirp bandwidth in Hz.

        Returns
        -------
        iq : ComplexArray  shape [N,]
        metadata : dict
        """
        mod = modulation if modulation is not None else self.modulation
        iq = np.zeros(self._n_samples, dtype=np.complex64)
        t_global = np.arange(self._n_samples, dtype=np.float64) / self.fs

        burst_starts: List[int] = []
        n = 0
        while n < self._n_samples:
            end = min(n + self._burst_len, self._n_samples)
            seg_len = end - n
            seg_t = np.arange(seg_len, dtype=np.float64) / self.fs

            if mod == "OOK":
                seg = self._ook(seg_t, symbol_rate)
            elif mod == "BPSK":
                seg = self._bpsk(seg_t, symbol_rate)
            elif mod == "FSK":
                seg = self._fsk(seg_t, symbol_rate, fsk_deviation)
            elif mod == "LFM":
                seg = self._lfm(seg_t, lfm_bandwidth)
            else:
                raise ValueError(f"Unknown modulation: {mod}")

            # Apply rise/fall envelope
            seg = self._apply_envelope(seg)

            # Upconvert to carrier
            if self.carrier_freq != 0.0:
                seg = (seg * np.exp(
                    1j * 2.0 * np.pi * self.carrier_freq * t_global[n:end]
                )).astype(np.complex64)

            iq[n:end] = seg
            burst_starts.append(n)
            n += self._interval_len

        meta: Metadata = {
            "signal_class": self.LABEL_BURST,
            "hop_rate": 0.0,
            "snr_db": 0.0,
            "carrier_freq": self.carrier_freq,
            "fs": self.fs,
            "hop_times": [],
            "hop_freqs": [],
            "duration": self.total_duration,
            "modulation": mod,
            "burst_starts_sec": [s / self.fs for s in burst_starts],
            "burst_duration_sec": self.burst_duration,
            "burst_interval_sec": self.burst_interval,
        }
        return iq, meta

    def generate_batch(self, n_samples: int) -> Tuple[NDArray[np.complex64], List[Metadata]]:
        """Generate a batch of burst signals.

        Parameters
        ----------
        n_samples:
            Number of signals to generate.

        Returns
        -------
        batch : shape [n_samples, N]
        metas : list of dict
        """
        batch = np.empty((n_samples, self._n_samples), dtype=np.complex64)
        metas: List[Metadata] = []
        modulations: List[Modulation] = ["OOK", "BPSK", "FSK", "LFM"]
        for i in range(n_samples):
            mod = modulations[self._rng.integers(len(modulations))]
            iq, meta = self.generate(modulation=mod)
            batch[i] = iq
            metas.append(meta)
        return batch, metas

    # ------------------------------------------------------------------ #
    # Modulation helpers (all return complex64, length = len(t))
    # ------------------------------------------------------------------ #

    def _ook(self, t: NDArray, symbol_rate: float) -> ComplexArray:
        sps = max(1, int(self.fs / symbol_rate))
        n_symbols = max(1, int(np.ceil(len(t) / sps)))
        bits = self._rng.integers(0, 2, size=n_symbols).astype(np.float32)
        envelope = np.repeat(bits, sps)[: len(t)]
        return envelope.astype(np.complex64)

    def _bpsk(self, t: NDArray, symbol_rate: float) -> ComplexArray:
        sps = max(1, int(self.fs / symbol_rate))
        n_symbols = max(1, int(np.ceil(len(t) / sps)))
        bits = self._rng.integers(0, 2, size=n_symbols)
        symbols = (2 * bits - 1).astype(np.float32)  # ±1
        baseband = np.repeat(symbols, sps)[: len(t)]
        carrier = np.exp(1j * 2.0 * np.pi * 0.0 * t)   # baseband
        return (baseband * carrier).astype(np.complex64)

    def _fsk(self, t: NDArray, symbol_rate: float, deviation: float) -> ComplexArray:
        sps = max(1, int(self.fs / symbol_rate))
        n_symbols = max(1, int(np.ceil(len(t) / sps)))
        bits = self._rng.integers(0, 2, size=n_symbols)
        freqs = np.where(bits, deviation, -deviation).astype(np.float32)
        freq_per_sample = np.repeat(freqs, sps)[: len(t)]
        phase = np.cumsum(2.0 * np.pi * freq_per_sample / self.fs)
        return np.exp(1j * phase).astype(np.complex64)

    def _lfm(self, t: NDArray, bandwidth: float) -> ComplexArray:
        chirp_rate = bandwidth / self.burst_duration
        phase = 2.0 * np.pi * (-bandwidth / 2.0 * t + 0.5 * chirp_rate * t ** 2)
        return np.exp(1j * phase).astype(np.complex64)

    # ------------------------------------------------------------------ #
    # Envelope shaping
    # ------------------------------------------------------------------ #

    def _apply_envelope(self, seg: ComplexArray) -> ComplexArray:
        """Apply raised-cosine rise/fall envelope to a burst segment."""
        n = len(seg)
        rf = min(self.rise_fall_samples, n // 2)
        if rf == 0:
            return seg
        # Raised cosine window edges
        t_rise = np.arange(rf, dtype=np.float32) / rf
        rise = 0.5 * (1.0 - np.cos(np.pi * t_rise)).astype(np.float32)
        fall = rise[::-1]
        envelope = np.ones(n, dtype=np.float32)
        envelope[:rf] = rise
        envelope[-rf:] = fall
        return (seg * envelope.astype(np.complex64))


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    gen = BurstGenerator(
        fs=10e6, carrier_freq=0.0, burst_duration=1e-4,
        burst_interval=5e-4, modulation="BPSK",
        total_duration=0.01, rng=rng,
    )

    for mod in ["OOK", "BPSK", "FSK", "LFM"]:
        iq, meta = gen.generate(modulation=mod)   # type: ignore[arg-type]
        log.info(
            "%s: shape=%s, n_bursts=%d",
            mod, iq.shape, len(meta["burst_starts_sec"]),
        )
        assert iq.dtype == np.complex64
        assert iq.shape == (100_000,)
        n_bursts = len(meta["burst_starts_sec"])
        expected_bursts = max(1, int(0.01 / 5e-4))
        assert abs(n_bursts - expected_bursts) <= 1, \
            f"{mod}: got {n_bursts} bursts, expected ~{expected_bursts}"

    batch, metas = gen.generate_batch(4)
    assert batch.shape == (4, 100_000)

    print("burst_generator.py self-test: OK")
