# src/evaluation/snr_vs_accuracy.py
"""
SNR vs. classification accuracy analysis.

Purpose:
    Evaluates a trained model across a sweep of SNR values and produces
    the SNR-accuracy curve — a standard EW receiver performance benchmark.
    Also generates per-class accuracy vs SNR plots.

DRDO Deliverable: Goal 5 — evaluation (snr robustness analysis).

Inputs:  trained model, test DataLoader or HDF5 path, SNR bins
Outputs: SNR-accuracy curve dict + matplotlib figures
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logger import get_logger

log = get_logger(__name__)

CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]


def evaluate_snr_sweep(
    model: nn.Module,
    loader: DataLoader,
    snr_bins: Optional[List[float]] = None,
    device: Optional[str] = None,
) -> Dict:
    """Evaluate a model at each SNR bin.

    Collects all predictions from the DataLoader (which must provide
    ``"snr_db"`` per sample), then buckets them into SNR bins and
    computes accuracy per bin.

    Parameters
    ----------
    model:       Trained PyTorch module in eval mode.
    loader:      DataLoader yielding batches with ``"iq"``, ``"label"``,
                 ``"snr_db"`` fields.
    snr_bins:    Left edges of SNR bins in dB.  Defaults to [-20, -15, …, 30].
    device:      Torch device.

    Returns
    -------
    dict with keys:
        snr_centers : list[float]   SNR bin centres in dB
        accuracy    : list[float]   accuracy per bin
        macro_f1    : list[float]   macro-F1 per bin
        per_class_acc: dict[class_name → list[float]]  per-class accuracy
        n_samples   : list[int]     number of samples per bin
    """
    if snr_bins is None:
        snr_bins = list(np.arange(-20.0, 31.0, 5.0))

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    all_preds, all_labels, all_snrs = [], [], []

    with torch.no_grad():
        for batch in loader:
            iq = batch["iq"].to(device)
            spec = batch.get("spectrogram")
            if spec is not None:
                spec = spec.to(device)
            try:
                out = model(iq, spec)
            except TypeError:
                out = model(iq)
            if isinstance(out, (tuple, list)):
                out = out[0]
            preds = out.argmax(-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].numpy().tolist())
            all_snrs.extend(batch["snr_db"].numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_snrs = np.array(all_snrs)

    bin_edges = snr_bins + [snr_bins[-1] + 5.0]
    snr_centers = [(a + b) / 2 for a, b in zip(bin_edges[:-1], bin_edges[1:])]

    accuracy_per_bin = []
    f1_per_bin = []
    n_per_bin = []
    per_class_acc: Dict[str, List[float]] = {c: [] for c in CLASS_NAMES}

    from sklearn.metrics import f1_score
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (all_snrs >= lo) & (all_snrs < hi)
        n = int(mask.sum())
        n_per_bin.append(n)
        if n == 0:
            accuracy_per_bin.append(float("nan"))
            f1_per_bin.append(float("nan"))
            for c in CLASS_NAMES:
                per_class_acc[c].append(float("nan"))
            continue

        bin_preds = all_preds[mask]
        bin_labels = all_labels[mask]
        acc = float((bin_preds == bin_labels).mean())
        f1 = float(f1_score(bin_labels, bin_preds, average="macro", zero_division=0))
        accuracy_per_bin.append(acc)
        f1_per_bin.append(f1)

        for ci, cname in enumerate(CLASS_NAMES):
            cls_mask = bin_labels == ci
            if cls_mask.sum() > 0:
                cls_acc = float((bin_preds[cls_mask] == ci).mean())
            else:
                cls_acc = float("nan")
            per_class_acc[cname].append(cls_acc)

    log.info("SNR sweep: %d bins, accuracy range [%.3f, %.3f]",
             len(snr_centers), np.nanmin(accuracy_per_bin), np.nanmax(accuracy_per_bin))

    return {
        "snr_centers": snr_centers,
        "accuracy": accuracy_per_bin,
        "macro_f1": f1_per_bin,
        "per_class_acc": per_class_acc,
        "n_samples": n_per_bin,
    }


def plot_snr_accuracy(
    results: Dict,
    save_path: Optional[str] = None,
    title: str = "Classification Accuracy vs SNR",
) -> None:
    """Plot the SNR-accuracy curve.

    Parameters
    ----------
    results:    Output of :func:`evaluate_snr_sweep`.
    save_path:  Save figure to this path if provided; else display.
    title:      Figure title.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed — cannot plot SNR curve.")
        return

    snrs = results["snr_centers"]
    accs = results["accuracy"]
    f1s = results["macro_f1"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(snrs, accs, "b-o", label="Accuracy", linewidth=2, markersize=5)
    ax.plot(snrs, f1s, "r--s", label="Macro-F1", linewidth=2, markersize=5)

    # Per-class lines (dashed, thin)
    for cname, vals in results["per_class_acc"].items():
        ax.plot(snrs, vals, "--", linewidth=1, alpha=0.5, label=f"{cname}")

    ax.axhline(0.9, color="green", linestyle=":", linewidth=1.5, label="90% target")
    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel("Performance", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(min(snrs) - 1, max(snrs) + 1)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        log.info("SNR-accuracy plot saved: %s", save_path)
    else:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 500
    snrs = rng.uniform(-20, 30, N)
    # Simulate model performance improving with SNR
    labels = rng.integers(0, 5, N)
    preds = np.where(snrs > 0, labels, rng.integers(0, 5, N))

    class FakeLoader:
        def __iter__(self):
            bs = 50
            for i in range(0, N, bs):
                import torch
                yield {
                    "iq": torch.zeros(bs, 2, 64),
                    "label": torch.from_numpy(labels[i:i+bs]),
                    "snr_db": torch.from_numpy(snrs[i:i+bs].astype(np.float32)),
                }

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(128, 5)
        def forward(self, x, spec=None):
            return self.fc(x.flatten(1))

    import torch
    model = FakeModel()
    results = evaluate_snr_sweep(model, FakeLoader(), device="cpu")
    log.info("SNR centres: %s", results["snr_centers"])
    log.info("Accuracy:    %s", [f"{v:.3f}" for v in results["accuracy"] if v == v])
    print("snr_vs_accuracy.py self-test: OK")
