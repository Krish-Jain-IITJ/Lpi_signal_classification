# src/models/baseline/svm_classifier.py
"""
SVM baseline classifier for LPI signal classification.

Purpose:
    Trains and evaluates an SVM with RBF kernel on the handcrafted feature
    set as a classical ML baseline, providing a performance lower bound for
    deep learning models.

DRDO Deliverable: Goal 1 — baseline classification (models/baseline).

Inputs:  Feature matrix [B, n_features], labels [B,].
Outputs: Trained SVC model; classification predictions and probabilities.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils.logger import get_logger

log = get_logger(__name__)

FloatArray = NDArray[np.float32]


class SVMClassifier:
    """SVM classifier with standardisation pipeline.

    Parameters
    ----------
    kernel:
        SVM kernel (``"rbf"``, ``"linear"``, etc.).
    C:
        Regularisation parameter.
    gamma:
        Kernel coefficient.
    probability:
        If *True*, enable probability estimates (required for soft voting).
    max_iter:
        Maximum solver iterations (-1 = no limit).
    class_weight:
        Class weighting scheme.
    """

    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 10.0,
        gamma: str = "scale",
        probability: bool = True,
        max_iter: int = 1000,
        class_weight: Optional[str] = "balanced",
    ) -> None:
        svc = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            probability=probability,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=42,
        )
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", svc),
        ])
        self._fitted = False

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def fit(self, X: FloatArray, y: NDArray) -> "SVMClassifier":
        """Fit the SVM on feature matrix *X* with labels *y*.

        Parameters
        ----------
        X:
            Feature matrix, shape ``[B, n_features]``.
        y:
            Integer class labels, shape ``[B,]``.

        Returns
        -------
        self
        """
        log.info("Training SVM on %d samples, %d features ...", *X.shape)
        self.pipeline.fit(X, y)
        self._fitted = True
        log.info("SVM training complete.")
        return self

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    def predict(self, X: FloatArray) -> NDArray:
        """Predict class labels.

        Parameters
        ----------
        X:
            Feature matrix, shape ``[B, n_features]``.

        Returns
        -------
        NDArray  shape [B,], int class indices.
        """
        self._require_fitted()
        return self.pipeline.predict(X)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """Predict class probabilities.

        Parameters
        ----------
        X:
            Feature matrix, shape ``[B, n_features]``.

        Returns
        -------
        FloatArray  shape [B, n_classes], probabilities.
        """
        self._require_fitted()
        return self.pipeline.predict_proba(X).astype(np.float32)

    def score(self, X: FloatArray, y: NDArray) -> float:
        """Return accuracy on (X, y)."""
        self._require_fitted()
        return float(self.pipeline.score(X, y))

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """Serialize model to disk with pickle."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self.pipeline, f)
        log.info("SVM saved to %s", p)

    @classmethod
    def load(cls, path: str) -> "SVMClassifier":
        """Load a serialised SVM pipeline from disk."""
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        obj = cls.__new__(cls)
        obj.pipeline = pipeline
        obj._fitted = True
        log.info("SVM loaded from %s", path)
        return obj

    # ------------------------------------------------------------------ #
    # Private
    # ------------------------------------------------------------------ #

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_train, n_test, n_feat = 200, 50, 20
    X_train = rng.standard_normal((n_train, n_feat)).astype(np.float32)
    y_train = rng.integers(0, 5, n_train)
    X_test = rng.standard_normal((n_test, n_feat)).astype(np.float32)
    y_test = rng.integers(0, 5, n_test)

    clf = SVMClassifier(C=1.0, max_iter=200)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    preds = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    log.info("SVM test accuracy: %.3f", acc)
    assert preds.shape == (n_test,)
    assert proba.shape == (n_test, 5)

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        tmp_path = tmp.name
    clf.save(tmp_path)
    clf2 = SVMClassifier.load(tmp_path)
    assert clf2.score(X_test, y_test) == acc
    os.unlink(tmp_path)

    print("svm_classifier.py self-test: OK")
