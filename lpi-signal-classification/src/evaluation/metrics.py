# src/evaluation/metrics.py
"""
Evaluation metrics for LPI classification and hop rate estimation.

Purpose:
    Central metrics module that computes classification metrics (accuracy,
    macro-F1, per-class precision/recall), regression metrics (MAE, RMSE,
    MAPE, relative error), and packages everything into a standardised
    report dict.

DRDO Deliverable: Goal 1, 2 & 5 — evaluation (evaluation module).

Inputs:  y_true [N,], y_pred [N,], hop_rate_true [N,], hop_rate_pred [N,]
Outputs: metrics dict + formatted summary string
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.utils.logger import get_logger

log = get_logger(__name__)

CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]


# ─────────────────────────────────────────────────────────────────────────── #
# Classification metrics
# ─────────────────────────────────────────────────────────────────────────── #

def classification_metrics(
    y_true: NDArray,
    y_pred: NDArray,
    y_proba: Optional[NDArray] = None,
    class_names: List[str] = CLASS_NAMES,
) -> Dict:
    """Compute comprehensive classification metrics.

    Parameters
    ----------
    y_true:     Ground-truth class labels [N,].
    y_pred:     Predicted class labels [N,].
    y_proba:    Predicted class probabilities [N, C] (for ROC-AUC).
    class_names: Human-readable class labels.

    Returns
    -------
    dict with keys:
        accuracy, macro_f1, weighted_f1, per_class_precision,
        per_class_recall, per_class_f1, per_class_support,
        confusion_matrix, roc_auc (if y_proba provided)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    metrics: Dict = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_precision": dict(zip(class_names, prec.tolist())),
        "per_class_recall": dict(zip(class_names, rec.tolist())),
        "per_class_f1": dict(zip(class_names, f1.tolist())),
        "per_class_support": dict(zip(class_names, support.tolist())),
        "confusion_matrix": cm,
    }

    if y_proba is not None:
        try:
            auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
            metrics["roc_auc_ovr"] = auc
        except Exception as e:
            log.warning("ROC-AUC computation failed: %s", e)

    log.info("Classification: acc=%.4f  macro_F1=%.4f  weighted_F1=%.4f",
             acc, macro_f1, weighted_f1)
    return metrics


# ─────────────────────────────────────────────────────────────────────────── #
# Regression metrics
# ─────────────────────────────────────────────────────────────────────────── #

def hop_rate_metrics(
    hr_true: NDArray,
    hr_pred: NDArray,
    fh_mask: Optional[NDArray] = None,
) -> Dict:
    """Compute hop rate estimation metrics.

    Parameters
    ----------
    hr_true:  True hop rates [N,] in hops/sec.
    hr_pred:  Predicted hop rates [N,] in hops/sec.
    fh_mask:  Boolean mask selecting only FH-class samples.
              If *None*, all samples are used.

    Returns
    -------
    dict with keys:
        mae, rmse, mape, median_abs_error, r2,
        mean_relative_error, within_10pct  (fraction within 10% error)
    """
    hr_true = np.asarray(hr_true, dtype=np.float64)
    hr_pred = np.asarray(hr_pred, dtype=np.float64)

    if fh_mask is not None:
        mask = np.asarray(fh_mask, dtype=bool)
        hr_true = hr_true[mask]
        hr_pred = hr_pred[mask]

    if len(hr_true) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}

    err = hr_pred - hr_true
    abs_err = np.abs(err)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    median_ae = float(np.median(abs_err))

    # MAPE (avoid division by zero)
    nonzero = hr_true != 0
    mape = float(np.mean(abs_err[nonzero] / np.abs(hr_true[nonzero])) * 100) \
        if nonzero.any() else float("nan")
    rel_err = float(np.mean(abs_err[nonzero] / np.abs(hr_true[nonzero]))) \
        if nonzero.any() else float("nan")

    within_10 = float((abs_err[nonzero] / np.abs(hr_true[nonzero]) <= 0.10).mean()) \
        if nonzero.any() else float("nan")

    # R²
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((hr_true - hr_true.mean()) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "median_abs_error": median_ae,
        "mape": mape,
        "mean_relative_error": rel_err,
        "within_10pct": within_10,
        "r2": r2,
    }
    log.info("Hop rate: MAE=%.1f  RMSE=%.1f  MAPE=%.1f%%  within10%%=%.3f",
             mae, rmse, mape, within_10)
    return metrics


# ─────────────────────────────────────────────────────────────────────────── #
# Combined report
# ─────────────────────────────────────────────────────────────────────────── #

def full_report(
    y_true: NDArray,
    y_pred: NDArray,
    hr_true: NDArray,
    hr_pred: NDArray,
    y_proba: Optional[NDArray] = None,
    save_path: Optional[str] = None,
) -> Dict:
    """Generate a full evaluation report.

    Parameters
    ----------
    y_true, y_pred:      Classification ground truth and predictions.
    hr_true, hr_pred:    Hop rate ground truth and predictions.
    y_proba:             Optional class probabilities for AUC.
    save_path:           If provided, save JSON report to this path.

    Returns
    -------
    dict combining classification and regression metrics.
    """
    # FH classes are labels 1 (FH_Slow) and 2 (FH_Fast)
    fh_mask = (np.asarray(y_true) == 1) | (np.asarray(y_true) == 2)

    cls_m = classification_metrics(y_true, y_pred, y_proba)
    hr_m = hop_rate_metrics(hr_true, hr_pred, fh_mask=fh_mask)

    report = {"classification": cls_m, "hop_rate": hr_m}

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(report, f, indent=2)
        log.info("Evaluation report saved: %s", p)

    return report


def format_report(report: Dict) -> str:
    """Format a report dict as a human-readable string."""
    cls = report["classification"]
    hr = report["hop_rate"]
    lines = [
        "=" * 55,
        "  LPI Evaluation Report",
        "=" * 55,
        f"  Accuracy         : {cls['accuracy']:.4f}",
        f"  Macro-F1         : {cls['macro_f1']:.4f}",
        f"  Weighted-F1      : {cls['weighted_f1']:.4f}",
        f"  ROC-AUC (OvR)    : {cls.get('roc_auc_ovr', 'N/A')}",
        "-" * 55,
        "  Per-class F1:",
    ]
    for name, v in cls["per_class_f1"].items():
        lines.append(f"    {name:<12}: {v:.4f}")
    lines += [
        "-" * 55,
        "  Hop Rate Regression (FH classes only):",
        f"    MAE              : {hr['mae']:.2f} hops/sec",
        f"    RMSE             : {hr['rmse']:.2f} hops/sec",
        f"    MAPE             : {hr['mape']:.2f} %",
        f"    Within ±10%      : {hr['within_10pct']:.3f}",
        f"    R²               : {hr['r2']:.4f}",
        "=" * 55,
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 1000
    y_true = rng.integers(0, 5, N)
    y_pred = y_true.copy()
    y_pred[:100] = rng.integers(0, 5, 100)   # 10% errors

    hr_true = rng.uniform(10, 10000, N)
    hr_pred = hr_true * rng.uniform(0.9, 1.1, N)

    report = full_report(y_true, y_pred, hr_true, hr_pred)
    print(format_report(report))

    assert report["classification"]["accuracy"] > 0.85
    assert report["hop_rate"]["mape"] < 15.0
    print("metrics.py self-test: OK")
