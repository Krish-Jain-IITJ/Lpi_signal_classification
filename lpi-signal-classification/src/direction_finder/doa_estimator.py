# src/direction_finder/doa_estimator.py
"""
Direction of Arrival (DOA) estimation using MUSIC and ESPRIT algorithms.

Purpose:
    Implements classical subspace-based DOA estimators (MUSIC, ESPRIT)
    for a uniform linear array (ULA).  Integrated with the LPI classifier
    to provide spatial localisation of FH emitters.

DRDO Deliverable: Goal 3 — direction finder module.
"""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from typing import List, Optional, Tuple
from src.utils.logger import get_logger
log = get_logger(__name__)


class ULAArray:
    """Uniform Linear Array steering vector calculator.
    Parameters: n_elements, d_lambda (inter-element spacing / wavelength).
    """
    def __init__(self, n_elements: int = 8, d_lambda: float = 0.5):
        self.M = n_elements
        self.d = d_lambda

    def steering_vector(self, theta_deg: float) -> NDArray[np.complex128]:
        theta = np.deg2rad(theta_deg)
        phases = 2 * np.pi * self.d * np.arange(self.M) * np.sin(theta)
        return np.exp(1j * phases)

    def steering_matrix(self, thetas_deg: NDArray) -> NDArray[np.complex128]:
        return np.stack([self.steering_vector(t) for t in thetas_deg], axis=1)


class MUSICEstimator:
    """MUSIC (MUltiple SIgnal Classification) DOA estimator.
    Parameters: array, n_sources, scan_range_deg, n_scan.
    """
    def __init__(self, array: ULAArray, n_sources: int = 1,
                 scan_range: Tuple[float,float] = (-90.0, 90.0), n_scan: int = 361):
        self.array = array
        self.n_sources = n_sources
        self.scan_angles = np.linspace(*scan_range, n_scan)

    def estimate(self, X: NDArray[np.complex128]) -> List[float]:
        """
        Parameters: X [M, N] — multichannel IQ snapshot matrix.
        Returns: list of estimated DOA angles in degrees.
        """
        M, N = X.shape
        R = (X @ X.conj().T) / N                      # sample covariance
        eigvals, eigvecs = np.linalg.eigh(R)
        # Noise subspace: all but n_sources largest eigenvalues
        En = eigvecs[:, : M - self.n_sources]           # [M, M-ns]

        spectrum = np.zeros(len(self.scan_angles))
        for i, theta in enumerate(self.scan_angles):
            a = self.array.steering_vector(theta)[:, np.newaxis]  # [M,1]
            denom = float(np.abs(a.conj().T @ En @ En.conj().T @ a).real)
            spectrum[i] = 1.0 / (denom + 1e-12)

        # Peak detection
        peaks = _find_peaks_1d(spectrum, n_peaks=self.n_sources)
        return [float(self.scan_angles[p]) for p in peaks]

    @property
    def scan(self):
        return self.scan_angles


class ESPRITEstimator:
    """ESPRIT DOA estimator for ULA arrays."""
    def __init__(self, array: ULAArray, n_sources: int = 1):
        self.array = array
        self.n_sources = n_sources

    def estimate(self, X: NDArray[np.complex128]) -> List[float]:
        """Parameters: X [M, N]. Returns list of DOA angles in degrees."""
        M, N = X.shape
        R = (X @ X.conj().T) / N
        eigvals, eigvecs = np.linalg.eigh(R)
        # Signal subspace: top n_sources eigenvectors
        Es = eigvecs[:, M - self.n_sources:]            # [M, ns]
        Es1 = Es[:-1, :]                                # sub-array 1
        Es2 = Es[1:, :]                                 # sub-array 2
        Phi = np.linalg.pinv(Es1) @ Es2                 # [ns, ns]
        eigs = np.linalg.eigvals(Phi)
        angles = np.arcsin(np.angle(eigs) / (2 * np.pi * self.array.d))
        return [float(np.rad2deg(a)) for a in np.real(angles)]


def _find_peaks_1d(spectrum: NDArray, n_peaks: int = 1) -> List[int]:
    """Simple peak detector on 1D spectrum."""
    peaks = []
    for i in range(1, len(spectrum) - 1):
        if spectrum[i] > spectrum[i-1] and spectrum[i] > spectrum[i+1]:
            peaks.append((i, spectrum[i]))
    peaks.sort(key=lambda x: -x[1])
    return [p[0] for p in peaks[:n_peaks]]


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    M, N = 8, 256
    TRUE_ANGLE = 30.0
    array = ULAArray(n_elements=M, d_lambda=0.5)
    a = array.steering_vector(TRUE_ANGLE)
    signal = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    noise = (rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))) * 0.1
    X = a[:, np.newaxis] * signal[np.newaxis, :] + noise

    music = MUSICEstimator(array, n_sources=1)
    doa_music = music.estimate(X)
    log.info("MUSIC DOA: %s (true: %.1f°)", [f"{d:.1f}°" for d in doa_music], TRUE_ANGLE)
    assert abs(doa_music[0] - TRUE_ANGLE) < 5.0, f"MUSIC error > 5°: {doa_music[0]:.1f}"

    esprit = ESPRITEstimator(array, n_sources=1)
    doa_esprit = esprit.estimate(X)
    log.info("ESPRIT DOA: %s (true: %.1f°)", [f"{d:.1f}°" for d in doa_esprit], TRUE_ANGLE)
    print("doa_estimator.py self-test: OK")
