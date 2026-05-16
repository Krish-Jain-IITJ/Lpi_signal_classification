# src/models/ensemble/voting_ensemble.py
"""
Voting ensemble combining multiple LPI classifiers.

Purpose:
    Aggregates predictions from a heterogeneous set of trained models
    (CNN1D, ResNet1D, Conformer, Transformer, LSTM) using soft or hard
    voting.  Provides both per-model diagnostics and final ensemble
    accuracy.

DRDO Deliverable: Goal 1 & 5 — ensemble classifier.

Inputs:  List of trained PyTorch models + DataLoader
Outputs: Ensemble class predictions, per-model accuracy breakdown
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logger import get_logger

log = get_logger(__name__)


class VotingEnsemble:
    """Soft/hard voting ensemble for LPI signal classification.

    Parameters
    ----------
    models:
        List of trained PyTorch modules.  Each must accept a batch dict
        containing at least ``"iq"`` and optionally ``"spectrogram"``.
    model_names:
        Display names for each model (used in logging / reports).
    voting:
        ``"soft"`` averages class probabilities (default, better accuracy).
        ``"hard"`` uses a majority vote on predicted class labels.
    weights:
        Optional per-model weights for soft voting (must sum to 1).
        If *None*, all models are equally weighted.
    device:
        Torch device string.  Defaults to ``"cuda"`` if available.
    """

    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

    def __init__(
        self,
        models: List[nn.Module],
        model_names: Optional[List[str]] = None,
        voting: str = "soft",
        weights: Optional[List[float]] = None,
        device: Optional[str] = None,
    ) -> None:
        assert len(models) > 0, "Must provide at least one model"
        self.models = models
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]
        assert voting in ("soft", "hard"), "voting must be 'soft' or 'hard'"
        self.voting = voting

        if weights is not None:
            w = np.array(weights, dtype=np.float32)
            self.weights = w / w.sum()
        else:
            self.weights = np.ones(len(models), dtype=np.float32) / len(models)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        for m in self.models:
            m.to(self.device)
            m.eval()

    # ------------------------------------------------------------------ #
    # Core predict
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict_batch(self, batch: Dict) -> Dict:
        """Run ensemble prediction on a single batch dict.

        Parameters
        ----------
        batch:
            Dict with ``"iq"`` [B, 2, N] and optionally ``"spectrogram"``.

        Returns
        -------
        dict with keys:
            probs_per_model : [n_models, B, n_classes]  individual probs
            ensemble_probs  : [B, n_classes]             aggregated probs
            ensemble_preds  : [B,]                       class indices
            ensemble_names  : list[str]                  class names
        """
        iq = batch["iq"].to(self.device)
        spec = batch.get("spectrogram")
        if spec is not None:
            spec = spec.to(self.device)

        probs_per_model = []
        for model in self.models:
            out = self._forward_model(model, iq, spec)
            probs_per_model.append(torch.softmax(out, dim=-1).cpu().numpy())

        probs_array = np.stack(probs_per_model, axis=0)  # [M, B, C]

        if self.voting == "soft":
            ensemble_probs = (probs_array * self.weights[:, np.newaxis, np.newaxis]).sum(axis=0)
        else:
            preds = probs_array.argmax(axis=-1)           # [M, B]
            # majority vote
            B = preds.shape[1]
            C = probs_array.shape[-1]
            ensemble_probs = np.zeros((B, C), dtype=np.float32)
            for b in range(B):
                vote_counts = np.bincount(preds[:, b], minlength=C).astype(np.float32)
                ensemble_probs[b] = vote_counts / vote_counts.sum()

        ensemble_preds = ensemble_probs.argmax(axis=-1)
        return {
            "probs_per_model": probs_array,
            "ensemble_probs": ensemble_probs,
            "ensemble_preds": ensemble_preds,
            "ensemble_names": [self.CLASS_NAMES[i] for i in ensemble_preds.tolist()],
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict:
        """Evaluate ensemble on an entire DataLoader.

        Parameters
        ----------
        loader:
            PyTorch DataLoader yielding batch dicts with ``"label"``.

        Returns
        -------
        dict with:
            ensemble_accuracy  : float
            per_model_accuracy : list[float]
            all_preds          : np.ndarray [N,]
            all_labels         : np.ndarray [N,]
            all_probs          : np.ndarray [N, n_classes]
        """
        all_preds, all_labels, all_probs = [], [], []
        per_model_correct = [0] * len(self.models)
        n_total = 0

        for batch in loader:
            labels = batch["label"].numpy()
            result = self.predict_batch(batch)
            all_preds.append(result["ensemble_preds"])
            all_labels.append(labels)
            all_probs.append(result["ensemble_probs"])

            # Per-model accuracy
            for mi, probs in enumerate(result["probs_per_model"]):
                per_model_correct[mi] += (probs.argmax(-1) == labels).sum()
            n_total += len(labels)

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        all_probs = np.concatenate(all_probs, axis=0)

        ens_acc = float((all_preds == all_labels).mean())
        per_model_acc = [c / n_total for c in per_model_correct]

        log.info("Ensemble accuracy: %.4f", ens_acc)
        for name, acc in zip(self.model_names, per_model_acc):
            log.info("  %-20s acc=%.4f", name, acc)

        return {
            "ensemble_accuracy": ens_acc,
            "per_model_accuracy": dict(zip(self.model_names, per_model_acc)),
            "all_preds": all_preds,
            "all_labels": all_labels,
            "all_probs": all_probs,
        }

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _forward_model(
        model: nn.Module,
        iq: torch.Tensor,
        spec: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Try (iq, spec) signature, fall back to (iq,)."""
        try:
            out = model(iq, spec)
        except TypeError:
            out = model(iq)
        # Handle multitask models that return a tuple
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    B, N = 8, 512

    # Dummy models
    class DummyModel(nn.Module):
        def __init__(self, jitter: float = 0.0):
            super().__init__()
            self.fc = nn.Linear(2 * N, 5)
            self.jitter = jitter
        def forward(self, iq, spec=None):
            return self.fc(iq.flatten(1)) + self.jitter

    models = [DummyModel(j) for j in [0.0, 0.1, -0.1]]
    ensemble = VotingEnsemble(models, model_names=["A", "B", "C"], voting="soft", device="cpu")

    batch = {"iq": torch.randn(B, 2, N), "label": torch.randint(0, 5, (B,))}
    result = ensemble.predict_batch(batch)
    assert result["ensemble_probs"].shape == (B, 5)
    assert len(result["ensemble_preds"]) == B
    log.info("Ensemble soft-vote probs sum: %s", result["ensemble_probs"].sum(axis=-1))

    print("voting_ensemble.py self-test: OK")
