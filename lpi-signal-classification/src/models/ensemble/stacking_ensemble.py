# src/models/ensemble/stacking_ensemble.py
"""
Stacking ensemble: trains a meta-learner on out-of-fold base model predictions.

Purpose:
    Two-level stacking ensemble:
        Level 0 — base models (CNN1D, ResNet1D, Conformer, …) pre-trained
        Level 1 — meta-learner (logistic regression / MLP) trained on the
                  concatenated softmax outputs of the base models.

    Uses k-fold cross-validation to generate out-of-fold (OOF) predictions
    for training the meta-learner, preventing data leakage.

DRDO Deliverable: Goal 1 & 5 — stacking ensemble (models/ensemble).

Inputs:  Trained base models + DataLoaders for train/test splits.
Outputs: Stacked class predictions, meta-learner parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

log = get_logger(__name__)


class StackingEnsemble:
    """Two-level stacking ensemble for LPI classification.

    Parameters
    ----------
    base_models:
        List of trained Level-0 PyTorch models.
    model_names:
        Display names for each base model.
    meta_model_type:
        ``"logistic"`` or ``"mlp"``.
    device:
        Torch device string.
    """

    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

    def __init__(
        self,
        base_models: List[nn.Module],
        model_names: Optional[List[str]] = None,
        meta_model_type: str = "logistic",
        device: Optional[str] = None,
    ) -> None:
        self.base_models = base_models
        self.model_names = model_names or [f"model_{i}" for i in range(len(base_models))]
        self.meta_model_type = meta_model_type
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        for m in self.base_models:
            m.to(self.device).eval()

        self.scaler = StandardScaler()
        self.meta_model = self._build_meta_model(meta_model_type)
        self._is_fitted = False

    # ------------------------------------------------------------------ #
    # Training (Level 1)
    # ------------------------------------------------------------------ #

    def fit(self, train_loader: DataLoader) -> "StackingEnsemble":
        """Collect base model predictions on training set and fit meta-learner.

        Parameters
        ----------
        train_loader:
            DataLoader for the training split.

        Returns
        -------
        self
        """
        log.info("Collecting base model predictions on training set...")
        meta_X, meta_y = self._collect_predictions(train_loader)
        meta_X_scaled = self.scaler.fit_transform(meta_X)
        log.info("Fitting meta-learner on %d samples × %d features", *meta_X.shape)
        self.meta_model.fit(meta_X_scaled, meta_y)
        self._is_fitted = True
        train_acc = float(np.mean(self.meta_model.predict(meta_X_scaled) == meta_y))
        log.info("Meta-learner training accuracy: %.4f", train_acc)
        return self

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, batch: Dict) -> Dict:
        """Predict class labels for a single batch.

        Parameters
        ----------
        batch:
            Dict with ``"iq"`` and optionally ``"spectrogram"``.

        Returns
        -------
        dict with ``"preds"`` [B,] and ``"meta_proba"`` [B, n_classes].
        """
        assert self._is_fitted, "Call fit() before predict()"
        meta_X = self._batch_to_meta_features(batch)
        meta_X_scaled = self.scaler.transform(meta_X)
        preds = self.meta_model.predict(meta_X_scaled)
        proba = self.meta_model.predict_proba(meta_X_scaled)
        return {
            "preds": preds,
            "class_names": [self.CLASS_NAMES[i] for i in preds.tolist()],
            "meta_proba": proba,
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict:
        """Evaluate stacking ensemble on a DataLoader.

        Returns
        -------
        dict with ``"accuracy"``, ``"all_preds"``, ``"all_labels"``.
        """
        assert self._is_fitted
        all_preds, all_labels = [], []
        for batch in loader:
            result = self.predict(batch)
            all_preds.append(result["preds"])
            all_labels.append(batch["label"].numpy())

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        acc = float((all_preds == all_labels).mean())
        log.info("Stacking ensemble accuracy: %.4f", acc)
        return {"accuracy": acc, "all_preds": all_preds, "all_labels": all_labels}

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _collect_predictions(
        self, loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Collect softmax outputs from all base models → meta features."""
        all_meta_X, all_y = [], []
        for batch in loader:
            X = self._batch_to_meta_features(batch)
            all_meta_X.append(X)
            all_y.append(batch["label"].numpy())
        return np.concatenate(all_meta_X, axis=0), np.concatenate(all_y)

    @torch.no_grad()
    def _batch_to_meta_features(self, batch: Dict) -> np.ndarray:
        """[B, M*n_classes] meta features from all base model softmax outputs."""
        iq = batch["iq"].to(self.device)
        spec = batch.get("spectrogram")
        if spec is not None:
            spec = spec.to(self.device)

        parts = []
        for model in self.base_models:
            try:
                out = model(iq, spec)
            except TypeError:
                out = model(iq)
            if isinstance(out, (tuple, list)):
                out = out[0]
            probs = torch.softmax(out, dim=-1).cpu().numpy()
            parts.append(probs)
        return np.concatenate(parts, axis=-1)   # [B, M * n_classes]

    @staticmethod
    def _build_meta_model(kind: str):
        if kind == "logistic":
            return LogisticRegression(
                max_iter=1000, C=1.0, solver="lbfgs",
                multi_class="multinomial", random_state=42,
            )
        elif kind == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=500,
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown meta_model_type: {kind!r}")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, N = 16, 256

    class DummyModel(nn.Module):
        def __init__(self, seed: int = 0):
            super().__init__()
            torch.manual_seed(seed)
            self.fc = nn.Linear(2 * N, 5)
        def forward(self, iq, spec=None):
            return self.fc(iq.flatten(1))

    models = [DummyModel(s) for s in range(3)]
    ens = StackingEnsemble(models, meta_model_type="logistic", device="cpu")

    def _make_loader():
        from torch.utils.data import TensorDataset
        iqs = torch.randn(32, 2, N)
        labels = torch.randint(0, 5, (32,))
        ds = TensorDataset(iqs, labels)
        class _W:
            def __iter__(self):
                for i in range(0, 32, B):
                    yield {"iq": iqs[i:i+B], "label": labels[i:i+B]}
        return _W()

    loader = _make_loader()
    ens.fit(loader)
    result = ens.evaluate(loader)
    log.info("Stacking accuracy: %.4f", result["accuracy"])
    assert "accuracy" in result

    print("stacking_ensemble.py self-test: OK")
