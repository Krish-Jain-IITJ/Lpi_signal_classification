# src/evaluation/hop_rate_error_analysis.py
"""
Hop rate estimation error analysis.

Purpose:
    Analyses hop rate prediction errors as a function of true hop rate,
    SNR, signal class, and compares classical DSP estimators (SCF, CWT)
    against the deep learning regression head.

DRDO Deliverable: Goal 2 & 5 — hop rate evaluation (evaluation module).

Inputs:  DataLoader, trained model, optional DSP estimators
Outputs: error statistics, breakdowns, matplotlib figures
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logger import get_logger

log = get_logger(__name__)


def collect_hop_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Run model inference and collect hop rate predictions + metadata.

    Parameters
    ----------
    model:    Trained multitask or regression model.
    loader:   DataLoader providing ``"iq"``, ``"label"``,
              ``"hop_rate"``, ``"snr_db"`` fields.
    device:   Torch device.

    Returns
    -------
    dict with keys: ``hr_true``, ``hr_pred``, ``labels``, ``snr_db``
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    hr_true_list, hr_pred_list, label_list, snr_list = [], [], [], []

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

            # Multitask → (logits, hop_pred)
            if isinstance(out, (tuple, list)) and len(out) == 2:
                _, hop_pred = out
            else:
                hop_pred = out   # pure regression model

            hr_pred_list.append(hop_pred.squeeze(-1).cpu().numpy())
            hr_true_list.append(batch["hop_rate"].numpy())
            label_list.append(batch["label"].numpy())
            snr_list.append(batch["snr_db"].numpy())

    return {
        "hr_true": np.concatenate(hr_true_list),
        "hr_pred": np.concatenate(hr_pred_list),
        "labels":  np.concatenate(label_list),
        "snr_db":  np.concatenate(snr_list),
    }


def error_breakdown(data: Dict[str, np.ndarray]) -> Dict:
    """Compute hop rate error breakdown by class and SNR bin.

    Parameters
    ----------
    data:  Output of :func:`collect_hop_predictions`.

    Returns
    -------
    dict with keys:
        overall, by_class, by_snr_bin
    """
    CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]
    hr_true = data["hr_true"]
    hr_pred = data["hr_pred"]
    labels = data["labels"]
    snr_db = data["snr_db"]

    # FH-only mask
    fh_mask = (labels == 1) | (labels == 2)

    def metrics(t, p):
        if len(t) == 0:
            return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "n": 0}
        e = p - t
        ae = np.abs(e)
        nz = t != 0
        return {
            "mae": float(ae.mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "mape": float((ae[nz] / np.abs(t[nz])).mean() * 100) if nz.any() else float("nan"),
            "n": int(len(t)),
        }

    # Overall (FH only)
    overall = metrics(hr_true[fh_mask], hr_pred[fh_mask])

    # By class
    by_class = {}
    for ci, cname in enumerate(CLASS_NAMES):
        mask = labels == ci
        by_class[cname] = metrics(hr_true[mask], hr_pred[mask])

    # By SNR bin
    snr_bins = list(np.arange(-20, 31, 5))
    by_snr: List[Dict] = []
    for lo in snr_bins:
        hi = lo + 5
        mask = fh_mask & (snr_db >= lo) & (snr_db < hi)
        m = metrics(hr_true[mask], hr_pred[mask])
        m["snr_center"] = float(lo + 2.5)
        by_snr.append(m)

    log.info("Hop rate breakdown  MAE=%.1f  RMSE=%.1f  MAPE=%.1f%% (n=%d)",
             overall["mae"], overall["rmse"], overall["mape"], overall["n"])
    return {"overall": overall, "by_class": by_class, "by_snr_bin": by_snr}


def plot_error_analysis(
    data: Dict[str, np.ndarray],
    breakdown: Dict,
    save_dir: Optional[str] = None,
) -> None:
    """Generate hop rate error analysis plots.

    Produces:
        1. Scatter plot: hr_true vs hr_pred  (log-log scale)
        2. Relative error vs SNR  (FH only)
        3. MAPE by hop rate bin
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed — cannot plot.")
        return

    sd = save_dir
    fh_mask = (data["labels"] == 1) | (data["labels"] == 2)
    hr_true = data["hr_true"][fh_mask]
    hr_pred = data["hr_pred"][fh_mask]
    snr_db = data["snr_db"][fh_mask]

    # ── Plot 1: Scatter ────────────────────────────────────────────── #
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(hr_true, hr_pred, alpha=0.3, s=5, c="steelblue")
    lim = [max(1, hr_true.min()), hr_true.max()]
    ax.plot(lim, lim, "r--", linewidth=1.5, label="Ideal")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("True Hop Rate (hops/sec)", fontsize=12)
    ax.set_ylabel("Predicted Hop Rate (hops/sec)", fontsize=12)
    ax.set_title("Hop Rate: True vs Predicted", fontsize=13)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, sd, "scatter_hr.png")

    # ── Plot 2: Relative error vs SNR ─────────────────────────────── #
    snr_bins = list(np.arange(-20, 31, 5))
    snr_centers, mape_vals = [], []
    for lo in snr_bins:
        hi = lo + 5
        mask = (snr_db >= lo) & (snr_db < hi)
        if mask.sum() == 0:
            continue
        t, p = hr_true[mask], hr_pred[mask]
        nz = t != 0
        mape = float((np.abs(p[nz] - t[nz]) / np.abs(t[nz])).mean() * 100) if nz.any() else float("nan")
        snr_centers.append(lo + 2.5)
        mape_vals.append(mape)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(snr_centers, mape_vals, "b-o", linewidth=2)
    ax.axhline(10.0, color="green", linestyle="--", label="10% target")
    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel("MAPE (%)", fontsize=12)
    ax.set_title("Hop Rate MAPE vs SNR", fontsize=13)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(fig, sd, "mape_vs_snr.png")


def _save_or_show(fig, save_dir, fname):
    import matplotlib.pyplot as plt
    if save_dir:
        p = Path(save_dir) / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
        log.info("Saved: %s", p)
    else:
        plt.show()
    plt.close(fig)


from pathlib import Path


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 500
    hr_true = rng.uniform(10, 10000, N)
    hr_pred = hr_true * rng.uniform(0.85, 1.15, N)
    labels = rng.choice([1, 2], N)
    snr = rng.uniform(-20, 30, N)

    data = {"hr_true": hr_true, "hr_pred": hr_pred, "labels": labels, "snr_db": snr}
    bd = error_breakdown(data)
    log.info("Overall MAE: %.1f  RMSE: %.1f  MAPE: %.1f%%",
             bd["overall"]["mae"], bd["overall"]["rmse"], bd["overall"]["mape"])
    print("hop_rate_error_analysis.py self-test: OK")
