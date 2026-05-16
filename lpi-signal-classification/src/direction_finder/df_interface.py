# src/direction_finder/df_interface.py
"""
Direction Finding interface for integrating classifier output with DF systems.

Purpose:
    Defines the standard data contract (DFInput / DFOutput dataclasses) used
    between the LPI classifier pipeline and a downstream direction-finding /
    geolocation module.  Also provides a mock DF adapter for unit testing.

DRDO Deliverable: Goal 3 — DF integration interface.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import numpy as np
from src.utils.logger import get_logger
log = get_logger(__name__)

@dataclass
class DFInput:
    """Classifier output packaged for a DF sub-system."""
    signal_class: int              # 0-4
    signal_class_name: str
    confidence: float
    hop_rate_est: float            # hops/sec (0 for non-FH)
    snr_db: float
    carrier_freq_hz: float
    iq_samples: np.ndarray         # complex64 [N,]
    timestamp_utc: str = ""
    sensor_id: str = "sensor_0"
    metadata: Dict = field(default_factory=dict)

@dataclass
class DFOutput:
    """Direction finding result passed downstream."""
    sensor_id: str
    timestamp_utc: str
    azimuth_deg: float             # estimated azimuth
    elevation_deg: float           # estimated elevation (0 for ground-based)
    doa_confidence: float          # 0-1
    tdoa_sec: Optional[float]      # TDOA measurement if multi-sensor
    fdoa_hz: Optional[float]       # FDOA measurement if multi-sensor
    emitter_id: Optional[str]      # associated track ID
    signal_class: int
    hop_rate_est: float
    metadata: Dict = field(default_factory=dict)

class DFAdapter:
    """Base adapter class. Override ``process`` in real hardware drivers."""
    def process(self, df_input: DFInput) -> DFOutput:
        raise NotImplementedError

class MockDFAdapter(DFAdapter):
    """Mock adapter that returns random DOA for testing."""
    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)
    def process(self, df_input: DFInput) -> DFOutput:
        az = float(self._rng.uniform(0, 360))
        el = float(self._rng.uniform(-10, 10))
        return DFOutput(
            sensor_id=df_input.sensor_id,
            timestamp_utc=df_input.timestamp_utc,
            azimuth_deg=az, elevation_deg=el,
            doa_confidence=float(self._rng.uniform(0.6, 0.99)),
            tdoa_sec=None, fdoa_hz=None, emitter_id=None,
            signal_class=df_input.signal_class,
            hop_rate_est=df_input.hop_rate_est,
        )

class DFPipeline:
    """Chains classifier output → DF adapter → DFOutput."""
    def __init__(self, adapter: DFAdapter):
        self.adapter = adapter
    def run(self, df_input: DFInput) -> DFOutput:
        log.debug("DF pipeline: class=%s  hop_rate=%.1f  SNR=%.1f dB",
                  df_input.signal_class_name, df_input.hop_rate_est, df_input.snr_db)
        return self.adapter.process(df_input)

if __name__ == "__main__":
    iq = np.exp(1j * np.linspace(0, 2*np.pi, 1000)).astype(np.complex64)
    inp = DFInput(signal_class=1, signal_class_name="FH_Slow", confidence=0.93,
                  hop_rate_est=500.0, snr_db=12.0, carrier_freq_hz=2.4e9, iq_samples=iq)
    pipeline = DFPipeline(MockDFAdapter())
    out = pipeline.run(inp)
    log.info("DF output: az=%.1f°  el=%.1f°  conf=%.3f", out.azimuth_deg, out.elevation_deg, out.doa_confidence)
    assert 0 <= out.azimuth_deg <= 360
    print("df_interface.py self-test: OK")
