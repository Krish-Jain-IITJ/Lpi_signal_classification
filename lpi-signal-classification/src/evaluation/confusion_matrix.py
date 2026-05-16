# src/evaluation/confusion_matrix.py
"""Confusion matrix visualisation utilities."""
from __future__ import annotations
from typing import List, Optional
import numpy as np
from src.utils.logger import get_logger
log = get_logger(__name__)
CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

def plot_confusion_matrix(y_true, y_pred, class_names=CLASS_NAMES,
                          normalize=True, save_path=None, title="Confusion Matrix"):
    try: import matplotlib.pyplot as plt
    except ImportError: log.warning("matplotlib not installed"); return
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fmt = ".2f"; vmax = 1.0
    else:
        cm_plot = cm; fmt = "d"; vmax = cm.max()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(tick_marks); ax.set_yticklabels(class_names)
    thresh = cm_plot.max() / 2.0
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            val = f"{cm_plot[i,j]:{fmt}}"
            ax.text(j, i, val, ha="center", va="center",
                    color="white" if cm_plot[i,j] > thresh else "black", fontsize=9)
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    ax.set_title(title); plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150); log.info("Confusion matrix saved: %s", save_path)
    else: plt.show()
    plt.close(fig)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 5, 200)
    y_pred = np.where(rng.random(200) > 0.2, y_true, rng.integers(0, 5, 200))
    plot_confusion_matrix(y_true, y_pred, normalize=True)
    print("confusion_matrix.py self-test: OK")
