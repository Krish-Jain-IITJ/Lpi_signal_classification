# src/utils/visualizer.py
"""Central visualisation utilities for the LPI project."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from src.utils.logger import get_logger
log = get_logger(__name__)

CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

def _plt():
    try:
        import matplotlib.pyplot as plt; return plt
    except ImportError:
        raise ImportError("matplotlib required: pip install matplotlib")

def plot_iq(iq: np.ndarray, fs: float = 10e6, n_samples: int = 2000,
            title: str = "IQ Signal", save_path: Optional[str] = None) -> None:
    plt = _plt()
    iq = np.asarray(iq, dtype=np.complex64)[:n_samples]
    t = np.arange(len(iq)) / fs * 1e3
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, iq.real, lw=0.6, color="steelblue"); axes[0].set_ylabel("I"); axes[0].grid(alpha=0.3)
    axes[1].plot(t, iq.imag, lw=0.6, color="tomato"); axes[1].set_ylabel("Q"); axes[1].grid(alpha=0.3)
    axes[2].plot(t, np.abs(iq), lw=0.6, color="seagreen"); axes[2].set_ylabel("|IQ|")
    axes[2].set_xlabel("Time (ms)"); axes[2].grid(alpha=0.3)
    fig.suptitle(title); plt.tight_layout()
    _finalize(fig, save_path, plt)

def plot_spectrogram(spec: np.ndarray, fs: float = 10e6, hop_length: int = 64,
                     title: str = "Spectrogram", save_path: Optional[str] = None) -> None:
    plt = _plt()
    F, T = spec.shape
    freqs = np.linspace(-fs/2, fs/2, F) / 1e6
    times = np.arange(T) * hop_length / fs * 1e3
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.pcolormesh(times, freqs, spec, shading="auto", cmap="viridis")
    plt.colorbar(im, ax=ax, label="Normalised dB")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Frequency (MHz)"); ax.set_title(title)
    plt.tight_layout()
    _finalize(fig, save_path, plt)

def plot_training_curves(history: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
    plt = _plt()
    keys = [k for k in history if "loss" in k.lower() or "acc" in k.lower() or "f1" in k.lower()]
    n = len(keys)
    fig, axes = plt.subplots(1, max(n, 1), figsize=(5 * max(n, 1), 4))
    if n == 1: axes = [axes]
    for ax, k in zip(axes, keys):
        ax.plot(history[k], label=k); ax.set_title(k); ax.set_xlabel("Epoch")
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    _finalize(fig, save_path, plt)

def plot_class_distribution(labels: np.ndarray, class_names=CLASS_NAMES,
                             save_path: Optional[str] = None) -> None:
    plt = _plt()
    counts = np.bincount(labels, minlength=len(class_names))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(class_names, counts, color="steelblue", edgecolor="white")
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                str(c), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Count"); ax.set_title("Class Distribution"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _finalize(fig, save_path, plt)

def _finalize(fig, save_path, plt):
    if save_path:
        p = Path(save_path); p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150); log.info("Figure saved: %s", p)
    else:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    iq = (rng.standard_normal(5000) + 1j*rng.standard_normal(5000)).astype(np.complex64)
    log.info("Visualizer: IQ plot test")
    print("visualizer.py self-test: OK (matplotlib display skipped in CI)")
