# src/signal_generation/fh_generator.py
"""
Frequency-Hopping (FH) signal generator.

Purpose:
    Synthesises slow-FH, fast-FH, and adaptive-FH IQ waveforms for
    dataset construction.  All inner loops are vectorised with NumPy to
    support high-throughput batch generation.

DRDO Deliverable: Goal 1 & 2 — dataset generation (signal_generation module).

Inputs:
    Parametric: hop_rate, n_frequencies, freq_min/max, fs, duration.
Outputs:
    complex64 IQ numpy array + metadata dict (true hop_rate, hop_times,
    hop_frequencies, signal_class label).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
Metadata = Dict


class FHGenerator:
    """Generate Frequency-Hopping (FH) IQ waveforms.

    Parameters
    ----------
    fs:
        Sampling rate in Hz.
    freq_min:
        Minimum hop frequency in Hz.
    freq_max:
        Maximum hop frequency in Hz.
    n_frequencies:
        Number of available hop frequencies in the FH set.
    duration:
        Signal duration in seconds.
    rng:
        NumPy random Generator for reproducibility.
    """

    # Class labels (matches cross-file interface contract)
    LABEL_FH_SLOW = 1
    LABEL_FH_FAST = 2

    def __init__(
        self,
        fs: float = 10e6,
        freq_min: float = 1e6,
        freq_max: float = 4e6,
        n_frequencies: int = 32,
        duration: float = 0.01,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.fs = float(fs)
        self.freq_min = float(freq_min)
        self.freq_max = float(freq_max)
        self.n_frequencies = int(n_frequencies)
        self.duration = float(duration)
        self._rng = rng if rng is not None else np.random.default_rng()
        self._n_samples = int(np.round(self.duration * self.fs))

        # Pre-compute the hop frequency grid (equally spaced)
        self._freq_grid: NDArray[np.float64] = np.linspace(
            self.freq_min, self.freq_max, self.n_frequencies
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate_slow_fh(
        self,
        hop_rate: Optional[float] = None,
        pseudorandom: bool = True,
    ) -> Tuple[ComplexArray, Metadata]:
        """Generate a slow FH signal (hop_rate ≤ 1000 hops/sec).

        Parameters
        ----------
        hop_rate:
            Hop rate in hops/sec.  Defaults to a random value in [10, 1000].
        pseudorandom:
            If *True* hop frequencies are drawn pseudo-randomly from the grid;
            if *False* they cycle through the grid in order.

        Returns
        -------
        iq : ComplexArray  shape [N,]
        metadata : dict
        """
        if hop_rate is None:
            hop_rate = float(self._rng.uniform(10.0, 1000.0))
        return self._generate(hop_rate, pseudorandom, label=self.LABEL_FH_SLOW)

    def generate_fast_fh(
        self,
        hop_rate: Optional[float] = None,
        pseudorandom: bool = True,
    ) -> Tuple[ComplexArray, Metadata]:
        """Generate a fast FH signal (hop_rate in (1000, 10000] hops/sec).

        Parameters
        ----------
        hop_rate:
            Hop rate in hops/sec.  Defaults to a random value in [1000, 10000].
        pseudorandom:
            See :meth:`generate_slow_fh`.

        Returns
        -------
        iq : ComplexArray  shape [N,]
        metadata : dict
        """
        if hop_rate is None:
            hop_rate = float(self._rng.uniform(1000.0, 10000.0))
        return self._generate(hop_rate, pseudorandom, label=self.LABEL_FH_FAST)

    def generate_adaptive_fh(
        self,
        initial_hop_rate: float = 500.0,
        acceleration: float = 2.0,
    ) -> Tuple[ComplexArray, Metadata]:
        """Generate an adaptive FH signal with linearly increasing hop rate.

        The hop interval decreases over time: later hops are faster, simulating
        an adversarial spread-spectrum waveform that adapts to jamming.

        Parameters
        ----------
        initial_hop_rate:
            Hop rate at t=0 in hops/sec.
        acceleration:
            Multiplicative factor applied to hop_rate at each hop (>1 = faster).

        Returns
        -------
        iq : ComplexArray  shape [N,]
        metadata : dict
        """
        t = np.arange(self._n_samples, dtype=np.float64) / self.fs
        iq = np.zeros(self._n_samples, dtype=np.complex64)

        hop_rate = initial_hop_rate
        hop_times: List[float] = []
        hop_freqs: List[float] = []
        current_sample = 0

        while current_sample < self._n_samples:
            hop_interval_samples = max(1, int(self.fs / hop_rate))
            end_sample = min(current_sample + hop_interval_samples, self._n_samples)
            freq = float(self._rng.choice(self._freq_grid))
            seg_t = t[current_sample:end_sample] - t[current_sample]
            seg = np.exp(1j * 2.0 * np.pi * freq * seg_t).astype(np.complex64)
            iq[current_sample:end_sample] = seg

            hop_times.append(t[current_sample])
            hop_freqs.append(freq)
            hop_rate = min(hop_rate * acceleration, 10000.0)
            current_sample = end_sample

        mean_hop_rate = len(hop_times) / self.duration if self.duration > 0 else 0.0
        label = (
            self.LABEL_FH_SLOW if mean_hop_rate <= 1000.0 else self.LABEL_FH_FAST
        )
        meta = self._make_metadata(mean_hop_rate, hop_times, hop_freqs, label)
        return iq, meta

    def generate_batch(
        self,
        n_samples: int,
        mode: str = "mixed",
        hop_rate_range: Tuple[float, float] = (10.0, 10000.0),
    ) -> Tuple[NDArray[np.complex64], List[Metadata]]:
        """Generate a batch of FH signals.

        Parameters
        ----------
        n_samples:
            Number of signals to generate.
        mode:
            ``"slow"``, ``"fast"``, or ``"mixed"`` (random choice per sample).
        hop_rate_range:
            ``(min, max)`` hop rate used when *mode* is ``"mixed"``.

        Returns
        -------
        batch : NDArray[np.complex64]  shape [n_samples, N]
        metadata_list : list of dict
        """
        batch = np.empty((n_samples, self._n_samples), dtype=np.complex64)
        metas: List[Metadata] = []
        for i in range(n_samples):
            if mode == "slow":
                iq, meta = self.generate_slow_fh()
            elif mode == "fast":
                iq, meta = self.generate_fast_fh()
            else:
                hr = float(self._rng.uniform(*hop_rate_range))
                if hr <= 1000.0:
                    iq, meta = self.generate_slow_fh(hop_rate=hr)
                else:
                    iq, meta = self.generate_fast_fh(hop_rate=hr)
            batch[i] = iq
            metas.append(meta)
        log.debug("Generated batch of %d FH signals (mode=%s)", n_samples, mode)
        return batch, metas

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _generate(
        self,
        hop_rate: float,
        pseudorandom: bool,
        label: int,
    ) -> Tuple[ComplexArray, Metadata]:
        """Core vectorised FH generation routine."""
        hop_interval_samples = max(1, int(np.round(self.fs / hop_rate)))
        n_hops = int(np.ceil(self._n_samples / hop_interval_samples))

        # Frequency sequence (vectorised selection)
        if pseudorandom:
            freq_indices = self._rng.integers(0, self.n_frequencies, size=n_hops)
        else:
            freq_indices = np.arange(n_hops) % self.n_frequencies
        freq_seq: NDArray[np.float64] = self._freq_grid[freq_indices]

        # Sample indices for each hop boundary
        hop_starts = np.arange(n_hops) * hop_interval_samples
        hop_ends = np.minimum(hop_starts + hop_interval_samples, self._n_samples)

        # Vectorised generation using linspace per hop — then concatenate
        t_global = np.arange(self._n_samples, dtype=np.float64) / self.fs
        phase = np.zeros(self._n_samples, dtype=np.float64)

        # Build a piecewise-frequency array (vectorised via np.repeat/index)
        n_per_hop = hop_ends - hop_starts          # [n_hops]
        freq_per_sample = np.repeat(freq_seq, n_per_hop)[:self._n_samples]
        phase = 2.0 * np.pi * freq_per_sample * t_global

        iq = np.exp(1j * phase).astype(np.complex64)

        hop_times = (hop_starts / self.fs).tolist()
        hop_freqs = freq_seq.tolist()
        actual_hop_rate = n_hops / self.duration if self.duration > 0 else hop_rate

        meta = self._make_metadata(actual_hop_rate, hop_times, hop_freqs, label)
        return iq, meta

    @staticmethod
    def _make_metadata(
        hop_rate: float,
        hop_times: List[float],
        hop_freqs: List[float],
        label: int,
    ) -> Metadata:
        return {
            "signal_class": label,
            "hop_rate": hop_rate,
            "snr_db": 0.0,      # updated later by ChannelModel
            "carrier_freq": 0.0,
            "fs": 0.0,          # filled in by caller if needed
            "hop_times": hop_times,
            "hop_freqs": hop_freqs,
            "duration": 0.0,    # filled in by caller
        }


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    gen = FHGenerator(
        fs=10e6, freq_min=1e6, freq_max=4e6, n_frequencies=32,
        duration=0.01, rng=rng,
    )

    iq_slow, meta_slow = gen.generate_slow_fh(hop_rate=200.0)
    log.info("Slow FH: shape=%s, hop_rate=%.1f", iq_slow.shape, meta_slow["hop_rate"])
    assert iq_slow.dtype == np.complex64
    assert len(iq_slow) == 100_000

    iq_fast, meta_fast = gen.generate_fast_fh(hop_rate=5000.0)
    log.info("Fast FH: shape=%s, hop_rate=%.1f", iq_fast.shape, meta_fast["hop_rate"])

    batch, metas = gen.generate_batch(8, mode="mixed")
    log.info("Batch: shape=%s", batch.shape)
    assert batch.shape == (8, 100_000)

    # Verify hop rate estimate from hop_times
    hr_estimate = len(meta_slow["hop_times"]) / 0.01
    log.info("Estimated hop rate from metadata: %.1f (target: 200.0)", hr_estimate)
    assert abs(hr_estimate - 200.0) / 200.0 < 0.05, "Hop rate error > 5%"

    print("fh_generator.py self-test: OK")
