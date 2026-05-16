# src/features/statistical_features.py
"""
Higher-order statistical features for AMC (Automatic Modulation Classification).

Purpose:
    Computes the standard Higher-Order Statistics (HOS) / Higher-Order Moments
    (HOM) feature set widely used in the signal intelligence literature for
    automatic modulation classification.  These features serve as inputs to
    the baseline SVM/RF/XGBoost classifiers.

DRDO Deliverable: Goal 1 & 3 — feature extraction (features module).

Reference:
    Swami, A. & Sadler, B.M. (2000). Hierarchical digital modulation
    classification using cumulants.  IEEE Trans. Commun., 48(3), 416–429.

Inputs:  complex64 IQ array [N,], optional sampling rate.
Outputs: dict of moment/cumulant values; flat feature vector (np.ndarray).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
FloatArray = NDArray[np.float32]


def extract_higher_order_moments(iq: ComplexArray) -> Dict[str, float]:
    """Compute the standard AMC higher-order moment/cumulant feature set.

    Computes moments M_{pq} = E[x^p · x*^q] and selected cumulants up to
    6th order following Swami & Sadler (2000).

    Parameters
    ----------
    iq:
        Complex IQ array, shape ``[N,]``.

    Returns
    -------
    dict
        Keys: ``mean``, ``variance``, ``skewness``, ``kurtosis``,
        ``M20``, ``M21``, ``M22``, ``M40``, ``M41``, ``M42``, ``M43``,
        ``M60``, ``C20``, ``C21``, ``C40``, ``C41``, ``C42``, ``C60``.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    x = iq.astype(np.complex128)
    N = len(x)

    # --- Basic real-valued stats on amplitude envelope ---
    amp = np.abs(x)
    mean_amp = float(amp.mean())
    var_amp = float(amp.var())
    skew_amp = float(stats.skew(amp))
    kurt_amp = float(stats.kurtosis(amp, fisher=False))

    # --- Complex moments M_{pq} = E[x^p * conj(x)^q] ---
    def moment(p: int, q: int) -> complex:
        return float(np.mean(x ** p * np.conj(x) ** q).real) if (p + q) % 2 == 0 \
            else complex(np.mean(x ** p * np.conj(x) ** q))

    M20 = float(np.abs(np.mean(x ** 2)))
    M21 = float(np.abs(np.mean(x ** 2 * np.conj(x))))
    M22 = float(np.mean(np.abs(x) ** 2))
    M40 = float(np.abs(np.mean(x ** 4)))
    M41 = float(np.abs(np.mean(x ** 4 * np.conj(x))))
    M42 = float(np.abs(np.mean(x ** 4 * np.conj(x) ** 2)))
    M43 = float(np.abs(np.mean(x ** 4 * np.conj(x) ** 3)))
    M60 = float(np.abs(np.mean(x ** 6)))

    # --- Cumulants C_{pq} ---
    # 2nd-order
    C20 = M20
    C21 = M22

    # 4th-order (using moment relations)
    C40 = M40 - 3.0 * M20 ** 2
    C41 = M41 - 3.0 * M20 * M21
    C42 = M42 - abs(M20) ** 2 - 2.0 * M21 ** 2
    C60 = M60 - 15.0 * M20 * M40 + 30.0 * M20 ** 3

    return {
        "mean": mean_amp,
        "variance": var_amp,
        "skewness": skew_amp,
        "kurtosis": kurt_amp,
        "M20": M20,
        "M21": M21,
        "M22": M22,
        "M40": M40,
        "M41": M41,
        "M42": M42,
        "M43": M43,
        "M60": M60,
        "C20": float(C20),
        "C21": float(C21),
        "C40": float(C40),
        "C41": float(C41),
        "C42": float(C42),
        "C60": float(C60),
    }


def extract_all(iq: ComplexArray, fs: float = 10e6) -> Tuple[FloatArray, List[str]]:
    """Extract all statistical features and return as a flat vector.

    Parameters
    ----------
    iq:
        Complex IQ array, shape ``[N,]``.
    fs:
        Sampling rate (currently unused; reserved for future spectral features).

    Returns
    -------
    feature_vector : FloatArray  shape [n_features,]
    feature_names  : list of str
    """
    hom = extract_higher_order_moments(iq)
    names = list(hom.keys())
    values = [float(v) for v in hom.values()]
    return np.array(values, dtype=np.float32), names


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 10_000

    # BPSK-like signal
    bits = 2 * rng.integers(0, 2, N).astype(np.float32) - 1
    iq_bpsk = bits.astype(np.complex64)

    feats = extract_higher_order_moments(iq_bpsk)
    log.info("BPSK HOM features: %s", {k: f"{v:.4f}" for k, v in feats.items()})
    assert "M42" in feats and "C40" in feats

    vec, names = extract_all(iq_bpsk)
    assert vec.shape[0] == len(names)
    log.info("Feature vector length: %d", len(names))

    print("statistical_features.py self-test: OK")
