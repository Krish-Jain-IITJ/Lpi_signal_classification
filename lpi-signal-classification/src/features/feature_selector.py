# src/features/feature_selector.py
"""
Feature selection and full feature-vector assembly for baseline classifiers.

Purpose:
    Assembles all handcrafted features (statistical, instantaneous, hop-rate)
    into a single flat vector and optionally applies variance-threshold /
    mutual-information based selection to reduce dimensionality before
    baseline classifier training.

DRDO Deliverable: Goal 1 — baseline classification pipeline (features module).

Inputs:  complex64 IQ array [N,], sampling rate fs.
Outputs: float32 feature vector [n_features,]; fitted selector for inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from src.features.hop_rate_features import extract_all_hop_features
from src.features.instantaneous_features import extract_all as extract_instant
from src.features.statistical_features import extract_all as extract_stat
from src.utils.logger import get_logger

log = get_logger(__name__)

FloatArray = NDArray[np.float32]
ComplexArray = NDArray[np.complex64]


class FeatureSelector:
    """Assemble and optionally select features from raw IQ signals.

    Parameters
    ----------
    fs:
        Sampling rate in Hz.
    use_stat:
        Include higher-order statistical features.
    use_instant:
        Include instantaneous amplitude/phase/frequency features.
    use_hop:
        Include hop rate estimator features.
    selection_method:
        ``"none"``  — use all features (default)
        ``"variance"`` — remove near-zero-variance features
        ``"mutual_info"`` — mutual information feature ranking (requires
        fitting on labelled data)
    n_features_to_select:
        Maximum features retained when *selection_method* is not ``"none"``.
    """

    def __init__(
        self,
        fs: float = 10e6,
        use_stat: bool = True,
        use_instant: bool = True,
        use_hop: bool = True,
        selection_method: str = "none",
        n_features_to_select: int = 50,
    ) -> None:
        self.fs = float(fs)
        self.use_stat = use_stat
        self.use_instant = use_instant
        self.use_hop = use_hop
        self.selection_method = selection_method
        self.n_features_to_select = n_features_to_select

        self._feature_names: Optional[List[str]] = None
        self._selected_indices: Optional[NDArray] = None
        self._fitted = False

    # ------------------------------------------------------------------ #
    # Feature extraction
    # ------------------------------------------------------------------ #

    def extract(self, iq: ComplexArray) -> Tuple[FloatArray, List[str]]:
        """Extract all enabled features from an IQ signal.

        Parameters
        ----------
        iq:
            Complex IQ signal, shape ``[N,]``.

        Returns
        -------
        features : FloatArray  shape [n_raw_features,]
        names    : list of str
        """
        iq = np.asarray(iq, dtype=np.complex64)
        parts: List[FloatArray] = []
        names: List[str] = []

        if self.use_stat:
            v, n = extract_stat(iq, self.fs)
            parts.append(v)
            names.extend(n)

        if self.use_instant:
            inst = extract_instant(iq, self.fs)
            scalar_keys = [
                "ia_mean", "ia_std", "ia_max",
                "ip_variance",
                "if_mean", "if_std", "if_range",
                "if_n_crossings", "if_entropy",
            ]
            inst_vec = np.array([float(inst[k]) for k in scalar_keys], dtype=np.float32)
            parts.append(inst_vec)
            names.extend([f"inst_{k}" for k in scalar_keys])

        if self.use_hop:
            hop = extract_all_hop_features(iq, self.fs)
            hop_vec = np.array(list(hop.values()), dtype=np.float32)
            parts.append(hop_vec)
            names.extend([f"hop_{k}" for k in hop.keys()])

        feature_vector = np.concatenate(parts).astype(np.float32)
        # Replace NaN/Inf
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
        return feature_vector, names

    def extract_batch(
        self,
        iqs: NDArray[np.complex64],
    ) -> Tuple[FloatArray, List[str]]:
        """Extract features for a batch of IQ signals.

        Parameters
        ----------
        iqs:
            IQ signals, shape ``[B, N]``.

        Returns
        -------
        features : FloatArray  shape [B, n_features]
        names    : list of str
        """
        rows, names = [], []
        for iq in iqs:
            v, n = self.extract(iq)
            rows.append(v)
            names = n
        return np.stack(rows, axis=0), names

    # ------------------------------------------------------------------ #
    # Fitting (optional feature selection)
    # ------------------------------------------------------------------ #

    def fit(
        self,
        X: FloatArray,
        y: Optional[NDArray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "FeatureSelector":
        """Fit the feature selector on a pre-extracted feature matrix.

        Parameters
        ----------
        X:
            Feature matrix, shape ``[B, n_raw_features]``.
        y:
            Class labels, shape ``[B,]`` (required for ``mutual_info``).
        feature_names:
            List of feature names matching columns of *X*.

        Returns
        -------
        self
        """
        self._feature_names = feature_names
        n_features = X.shape[1]

        if self.selection_method == "none":
            self._selected_indices = np.arange(n_features)

        elif self.selection_method == "variance":
            variances = X.var(axis=0)
            threshold = variances.mean() * 0.01
            self._selected_indices = np.where(variances > threshold)[0]
            if len(self._selected_indices) > self.n_features_to_select:
                top = np.argsort(variances[self._selected_indices])[::-1]
                self._selected_indices = self._selected_indices[top[: self.n_features_to_select]]

        elif self.selection_method == "mutual_info":
            from sklearn.feature_selection import mutual_info_classif
            if y is None:
                raise ValueError("Labels required for mutual_info selection.")
            mi = mutual_info_classif(X, y, random_state=42)
            self._selected_indices = np.argsort(mi)[::-1][: self.n_features_to_select]

        else:
            raise ValueError(f"Unknown selection method: {self.selection_method!r}")

        self._fitted = True
        log.info(
            "FeatureSelector fitted: %d → %d features (%s)",
            n_features, len(self._selected_indices), self.selection_method,
        )
        return self

    def transform(self, X: FloatArray) -> FloatArray:
        """Apply fitted selection to a feature matrix.

        Parameters
        ----------
        X:
            Feature matrix, shape ``[B, n_raw_features]`` or ``[n_raw_features,]``.

        Returns
        -------
        FloatArray
            Reduced feature matrix, shape ``[B, n_selected]``.
        """
        if not self._fitted or self._selected_indices is None:
            raise RuntimeError("Call fit() before transform().")
        if X.ndim == 1:
            return X[self._selected_indices]
        return X[:, self._selected_indices]

    def fit_transform(
        self,
        X: FloatArray,
        y: Optional[NDArray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> FloatArray:
        return self.fit(X, y, feature_names).transform(X)

    @property
    def selected_names(self) -> Optional[List[str]]:
        """Feature names after selection (or *None* if not fitted)."""
        if self._feature_names is None or self._selected_indices is None:
            return None
        return [self._feature_names[i] for i in self._selected_indices]


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    fs = 10e6
    N = 4096

    selector = FeatureSelector(fs=fs, selection_method="variance", n_features_to_select=30)

    # Generate a few signals
    iqs = []
    for _ in range(10):
        iq = (rng.standard_normal(N) + 1j * rng.standard_normal(N)).astype(np.complex64)
        iqs.append(iq)

    X, names = selector.extract_batch(np.stack(iqs))
    log.info("Raw feature matrix: %s  (%d feature names)", X.shape, len(names))
    assert X.shape[0] == 10

    X_sel = selector.fit_transform(X, feature_names=names)
    log.info("Reduced feature matrix: %s  (selected: %s)", X_sel.shape, selector.selected_names[:5])
    assert X_sel.shape[1] <= 30

    print("feature_selector.py self-test: OK")
