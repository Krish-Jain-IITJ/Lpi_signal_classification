# src/direction_finder/emitter_tracker.py
"""
Multi-emitter tracker using Kalman filter for FH emitter geolocation.

Purpose:
    Maintains tracks of active FH emitters across time using a constant-
    velocity Kalman filter.  Associates new DF measurements with existing
    tracks (nearest-neighbour gating) and spawns new tracks for unmatched
    measurements.

DRDO Deliverable: Goal 3 — emitter tracking (direction_finder module).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from src.utils.logger import get_logger
log = get_logger(__name__)


@dataclass
class EmitterTrack:
    """State of a single tracked emitter."""
    track_id: str
    state: np.ndarray          # [az, az_dot, el, el_dot]
    cov: np.ndarray            # 4×4 covariance matrix
    signal_class: int
    hop_rate_est: float
    last_update_time: float
    n_updates: int = 0
    is_confirmed: bool = False
    history: List[Dict] = field(default_factory=list)


class KalmanTracker:
    """2D Kalman filter tracker for azimuth/elevation tracks.

    State: [az, az_dot, el, el_dot]
    Measurement: [az, el]
    Model: constant velocity with process noise.
    """

    def __init__(self, dt: float = 1.0, process_noise: float = 0.1,
                 meas_noise_az: float = 2.0, meas_noise_el: float = 2.0,
                 gate_distance: float = 15.0, confirm_hits: int = 3):
        self.dt = dt
        self.gate = gate_distance
        self.confirm_hits = confirm_hits
        self._tracks: Dict[str, EmitterTrack] = {}
        self._track_counter = 0

        # State transition matrix
        self.F = np.array([[1, dt, 0,  0],
                           [0,  1, 0,  0],
                           [0,  0, 1, dt],
                           [0,  0, 0,  1]], dtype=np.float64)
        # Measurement matrix [az, el]
        self.H = np.array([[1, 0, 0, 0],
                           [0, 0, 1, 0]], dtype=np.float64)
        q = process_noise
        self.Q = np.diag([q, q/dt, q, q/dt])
        self.R = np.diag([meas_noise_az**2, meas_noise_el**2])

    # ── Public API ─────────────────────────────────────────────────── #

    def update(self, measurements: List[Dict], timestamp: float) -> List[EmitterTrack]:
        """Process one batch of measurements and update/spawn tracks.

        Parameters
        ----------
        measurements: List of dicts with keys: az, el, signal_class, hop_rate.
        timestamp:    Current time in seconds.

        Returns
        -------
        List of confirmed tracks.
        """
        # Predict all existing tracks
        for t in self._tracks.values():
            t.state, t.cov = self._predict(t.state, t.cov)

        # Associate measurements
        used_meas = set()
        for tid, track in list(self._tracks.items()):
            best_meas, best_dist = None, self.gate
            for mi, m in enumerate(measurements):
                if mi in used_meas: continue
                dist = self._maha_dist(track.state, track.cov,
                                       np.array([m["az"], m["el"]]))
                if dist < best_dist:
                    best_dist = dist; best_meas = mi
            if best_meas is not None:
                m = measurements[best_meas]
                track.state, track.cov = self._correct(
                    track.state, track.cov, np.array([m["az"], m["el"]]))
                track.n_updates += 1
                track.last_update_time = timestamp
                track.hop_rate_est = m.get("hop_rate", track.hop_rate_est)
                track.signal_class = m.get("signal_class", track.signal_class)
                track.is_confirmed = track.n_updates >= self.confirm_hits
                track.history.append({"t": timestamp, "az": track.state[0], "el": track.state[2]})
                used_meas.add(best_meas)

        # Spawn new tracks for unmatched measurements
        for mi, m in enumerate(measurements):
            if mi not in used_meas:
                self._spawn_track(m, timestamp)

        # Prune stale tracks
        self._prune(timestamp, max_age=5 * self.dt)

        return [t for t in self._tracks.values() if t.is_confirmed]

    @property
    def tracks(self) -> Dict[str, EmitterTrack]:
        return self._tracks

    # ── Private ────────────────────────────────────────────────────── #

    def _predict(self, state, cov):
        state_pred = self.F @ state
        cov_pred = self.F @ cov @ self.F.T + self.Q
        return state_pred, cov_pred

    def _correct(self, state, cov, z):
        S = self.H @ cov @ self.H.T + self.R
        K = cov @ self.H.T @ np.linalg.inv(S)
        innovation = z - self.H @ state
        state_upd = state + K @ innovation
        cov_upd = (np.eye(4) - K @ self.H) @ cov
        return state_upd, cov_upd

    def _maha_dist(self, state, cov, z):
        innov = z - self.H @ state
        S = self.H @ cov @ self.H.T + self.R
        return float(innov.T @ np.linalg.inv(S) @ innov)

    def _spawn_track(self, m: Dict, t: float):
        self._track_counter += 1
        tid = f"T{self._track_counter:04d}"
        state = np.array([m["az"], 0.0, m["el"], 0.0], dtype=np.float64)
        cov = np.diag([10.0, 1.0, 10.0, 1.0])
        self._tracks[tid] = EmitterTrack(
            track_id=tid, state=state, cov=cov,
            signal_class=m.get("signal_class", -1),
            hop_rate_est=m.get("hop_rate", 0.0),
            last_update_time=t, n_updates=1,
        )
        log.debug("Spawned track %s at az=%.1f el=%.1f", tid, m["az"], m["el"])

    def _prune(self, current_t: float, max_age: float):
        stale = [tid for tid, t in self._tracks.items()
                 if (current_t - t.last_update_time) > max_age]
        for tid in stale:
            log.debug("Pruned stale track %s", tid)
            del self._tracks[tid]


if __name__ == "__main__":
    tracker = KalmanTracker(dt=0.5, confirm_hits=3)
    rng = np.random.default_rng(42)
    for step in range(10):
        meas = [{"az": 45.0 + rng.uniform(-2, 2), "el": 5.0 + rng.uniform(-1, 1),
                 "signal_class": 1, "hop_rate": 500.0}]
        confirmed = tracker.update(meas, timestamp=step * 0.5)
        log.info("Step %2d | tracks=%d | confirmed=%d", step, len(tracker.tracks), len(confirmed))
    assert len(confirmed) >= 1, "Should have at least one confirmed track"
    print("emitter_tracker.py self-test: OK")
