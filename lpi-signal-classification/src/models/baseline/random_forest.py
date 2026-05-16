# src/models/baseline/random_forest.py
"""
Random Forest baseline classifier for LPI signal classification.

Purpose:
    Trains an RF ensemble on the handcrafted feature set as a strong
    classical baseline with built-in feature importance scores.

DRDO Deliverable: Goal 1 — baseline classification (models/baseline).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from src.utils.logger import get_logger

log = get_logger(__name__)
FloatArray = NDArray[np.float32]


class RFClassifier:
    """Random Forest LPI signal classifier.

    Parameters
    ----------
    n_estimators:
        Number of trees.
    max_depth:
        Maximum tree depth (*None* = expand until leaves are pure).
    class_weight:
        ``"balanced"`` recommended for imbalanced class counts.
    n_jobs:
        Parallel jobs (-1 = all CPUs).
    """

    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        class_weight: str = "balanced",
        n_jobs: int = -1,
    ) -> None:
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=42,
        )
        self._fitted = False
        self._feature_names: Optional[List[str]] = None

    def fit(
        self,
        X: FloatArray,
        y: NDArray,
        feature_names: Optional[List[str]] = None,
    ) -> "RFClassifier":
        log.info("Training RF on %d samples, %d features ...", *X.shape)
        self.model.fit(X, y)
        self._fitted = True
        self._feature_names = feature_names
        log.info("RF training complete.")
        return self

    def predict(self, X: FloatArray) -> NDArray:
        self._check_fitted()
        return self.model.predict(X)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        self._check_fitted()
        return self.model.predict_proba(X).astype(np.float32)

    def score(self, X: FloatArray, y: NDArray) -> float:
        self._check_fitted()
        return float(self.model.score(X, y))

    def feature_importances(self) -> NDArray:
        """Return Gini feature importances, shape [n_features,]."""
        self._check_fitted()
        return self.model.feature_importances_

    def top_features(self, n: int = 10) -> List[str]:
        """Return names of the *n* most important features."""
        imp = self.feature_importances()
        idx = np.argsort(imp)[::-1][:n]
        if self._feature_names:
            return [self._feature_names[i] for i in idx]
        return [f"feature_{i}" for i in idx]

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({"model": self.model, "feature_names": self._feature_names}, f)
        log.info("RF saved to %s", p)

    @classmethod
    def load(cls, path: str) -> "RFClassifier":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls.__new__(cls)
        obj.model = data["model"]
        obj._feature_names = data.get("feature_names")
        obj._fitted = True
        return obj

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.standard_normal((300, 30)).astype(np.float32)
    y = rng.integers(0, 5, 300)
    clf = RFClassifier(n_estimators=50)
    clf.fit(X, y, feature_names=[f"f{i}" for i in range(30)])
    acc = clf.score(X[:50], y[:50])
    log.info("RF accuracy: %.3f  top features: %s", acc, clf.top_features(3))
    assert clf.predict_proba(X[:10]).shape == (10, 5)
    print("random_forest.py self-test: OK")
