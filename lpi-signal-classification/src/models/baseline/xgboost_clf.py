# src/models/baseline/xgboost_clf.py
"""
XGBoost baseline classifier for LPI signal classification.

Purpose:
    Trains an XGBoost gradient-boosted tree classifier on the handcrafted
    feature set.  XGBoost typically outperforms SVM and RF on tabular
    feature data with imbalanced classes.

DRDO Deliverable: Goal 1 — baseline classification (models/baseline).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from src.utils.logger import get_logger

log = get_logger(__name__)
FloatArray = NDArray[np.float32]


class XGBClassifier:
    """XGBoost LPI signal classifier.

    Parameters
    ----------
    n_estimators:
        Number of boosting rounds.
    max_depth:
        Maximum tree depth.
    learning_rate:
        Step size shrinkage.
    subsample:
        Row sub-sample ratio per tree.
    colsample_bytree:
        Feature sub-sample ratio per tree.
    n_jobs:
        Parallel jobs (-1 = all CPUs).
    """

    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        n_jobs: int = -1,
    ) -> None:
        try:
            from xgboost import XGBClassifier as _XGB
        except ImportError as exc:
            raise ImportError("xgboost required: pip install xgboost") from exc
        from xgboost import XGBClassifier as _XGB

        self.model = _XGB(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            n_jobs=n_jobs,
            objective="multi:softprob",
            num_class=5,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
        )
        self._fitted = False
        self._feature_names: Optional[List[str]] = None

    def fit(
        self,
        X: FloatArray,
        y: NDArray,
        eval_set: Optional[List[Tuple]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "XGBClassifier":
        log.info("Training XGBoost on %d samples, %d features ...", *X.shape)
        kwargs = {}
        if eval_set:
            kwargs["eval_set"] = eval_set
            kwargs["verbose"] = False
        self.model.fit(X, y, **kwargs)
        self._fitted = True
        self._feature_names = feature_names
        log.info("XGBoost training complete.")
        return self

    def predict(self, X: FloatArray) -> NDArray:
        self._check()
        return self.model.predict(X)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        self._check()
        return self.model.predict_proba(X).astype(np.float32)

    def score(self, X: FloatArray, y: NDArray) -> float:
        self._check()
        preds = self.predict(X)
        return float((preds == y).mean())

    def feature_importances(self) -> NDArray:
        self._check()
        return self.model.feature_importances_

    def top_features(self, n: int = 10) -> List[str]:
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
        log.info("XGBoost saved to %s", p)

    @classmethod
    def load(cls, path: str) -> "XGBClassifier":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls.__new__(cls)
        obj.model = data["model"]
        obj._feature_names = data.get("feature_names")
        obj._fitted = True
        return obj

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    try:
        import xgboost  # noqa: F401
    except ImportError:
        print("xgboost_clf.py self-test: SKIPPED (xgboost not installed)")
        exit(0)

    rng = np.random.default_rng(42)
    X = rng.standard_normal((300, 30)).astype(np.float32)
    y = rng.integers(0, 5, 300)
    clf = XGBClassifier(n_estimators=20, max_depth=3)
    clf.fit(X, y, feature_names=[f"f{i}" for i in range(30)])
    acc = clf.score(X[:50], y[:50])
    log.info("XGB accuracy: %.3f  top features: %s", acc, clf.top_features(3))
    assert clf.predict_proba(X[:10]).shape == (10, 5)
    print("xgboost_clf.py self-test: OK")
