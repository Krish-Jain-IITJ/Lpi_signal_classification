# src/training/callbacks.py
"""
Custom PyTorch Lightning callbacks for LPI model training.

Purpose:
    Packages all project-specific callbacks (checkpointing, early stopping,
    LR monitor, SNR curriculum, per-class F1 logging) into a single
    ``build_callbacks`` factory consumed by trainer.py.

DRDO Deliverable: Goal 1 & 4 — training pipeline utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional


from src.utils.logger import get_logger
from src.utils.config_parser import Config

log = get_logger(__name__)

try:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import (
        ModelCheckpoint,
        EarlyStopping,
        LearningRateMonitor,
        RichProgressBar,
    )
    _PL = True
except ImportError:
    _PL = False


if _PL:
    class F1ScoreCallback(pl.Callback):
        """Compute and log macro-F1 on val epoch end."""

        def __init__(self, n_classes: int = 5) -> None:
            super().__init__()
            self.n_classes = n_classes
            self._preds: List = []
            self._labels: List = []

        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            import torch
            with torch.no_grad():
                logits = pl_module(batch["iq"])
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
            self._preds.extend(logits.argmax(-1).cpu().tolist())
            self._labels.extend(batch["label"].cpu().tolist())

        def on_validation_epoch_end(self, trainer, pl_module):
            import numpy as np
            from sklearn.metrics import f1_score
            if not self._preds:
                return
            f1 = f1_score(self._labels, self._preds, average="macro", zero_division=0)
            pl_module.log("val_f1", f1, prog_bar=True)
            log.info("Epoch %d | val_f1=%.4f", trainer.current_epoch, f1)
            self._preds.clear()
            self._labels.clear()

    class SNRCurriculumCallback(pl.Callback):
        """Curriculum learning: gradually decrease minimum training SNR.

        Starts training with high-SNR (easy) samples, then introduces
        progressively harder low-SNR samples.

        Parameters
        ----------
        start_snr_db:   Starting minimum SNR (dB) — easy samples only.
        end_snr_db:     Final minimum SNR (dB) — full range.
        warmup_epochs:  Number of epochs to ramp from start to end SNR.
        """

        def __init__(
            self,
            start_snr_db: float = 10.0,
            end_snr_db: float = -20.0,
            warmup_epochs: int = 20,
        ) -> None:
            super().__init__()
            self.start_snr = start_snr_db
            self.end_snr = end_snr_db
            self.warmup = warmup_epochs

        def on_train_epoch_start(self, trainer, pl_module) -> None:
            epoch = trainer.current_epoch
            if epoch >= self.warmup:
                current_snr = self.end_snr
            else:
                frac = epoch / self.warmup
                current_snr = self.start_snr + frac * (self.end_snr - self.start_snr)
            # Expose for DataModule to read (if it supports dynamic SNR filtering)
            trainer.datamodule._current_min_snr = current_snr
            pl_module.log("curriculum_snr_min", current_snr)
            log.debug("Curriculum SNR min: %.1f dB (epoch %d)", current_snr, epoch)


    class DashboardCallback(pl.Callback):
        """Write real-time metrics to JSON for the laboratory dashboard."""

        def __init__(self, output_path: str = "../dashboard/metrics.json") -> None:
            super().__init__()
            self.output_path = Path(output_path)
            self._metrics = {
                "train_loss": 0.0,
                "train_acc": 0.0,
                "val_f1": 0.0,
                "epoch": 0,
                "status": "IDLE"
            }

        def on_train_start(self, trainer, pl_module):
            self._metrics["status"] = "TRAINING"
            self._write()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % 10 == 0:
                self._metrics["train_loss"] = float(trainer.callback_metrics.get("train_loss", 0.0))
                self._metrics["train_acc"] = float(trainer.callback_metrics.get("train_acc", 0.0))
                
                # Capture real spectral snapshot from the batch
                try:
                    import torch
                    import numpy as np
                    iq_sample = batch["iq"][0].detach().cpu() # [2, N]
                    # Compute magnitude: sqrt(I^2 + Q^2)
                    mag = torch.sqrt(iq_sample[0]**2 + iq_sample[1]**2)
                    # Downsample to 320 points for dashboard
                    N = mag.size(0)
                    indices = torch.linspace(0, N-1, 320).long()
                    downsampled = mag[indices].numpy()
                    # Normalize for visualization [0, 255]
                    max_val = downsampled.max() if downsampled.max() > 0 else 1.0
                    self._metrics["spectral_data"] = (downsampled / max_val * 255).tolist()
                except Exception:
                    pass
                
                self._write()


        def on_validation_epoch_end(self, trainer, pl_module):
            self._metrics["val_f1"] = float(trainer.callback_metrics.get("val_f1", 0.0))
            self._metrics["epoch"] = trainer.current_epoch
            self._write()

        def on_train_end(self, trainer, pl_module):
            self._metrics["status"] = "FINISHED"
            self._write()

        def _write(self):
            import json
            try:
                with open(self.output_path, "w") as f:
                    json.dump(self._metrics, f)
            except Exception:
                pass


def build_callbacks(train_cfg: Config) -> List:
    """Build and return the standard callback list from config.

    Parameters
    ----------
    train_cfg:
        Parsed train_config.yaml :class:`Config` object.

    Returns
    -------
    list of pl.Callback
    """
    if not _PL:
        return []

    callbacks = []

    # Dashboard Data Bridge
    callbacks.append(DashboardCallback())

    # ModelCheckpoint
    ck_cfg = train_cfg.checkpoint
    callbacks.append(ModelCheckpoint(
        dirpath=train_cfg.checkpoint_dir,
        filename=str(ck_cfg.filename),
        monitor=str(ck_cfg.monitor),
        mode=str(ck_cfg.mode),
        save_top_k=int(ck_cfg.save_top_k),
        save_last=True,
        verbose=True,
    ))

    # EarlyStopping
    es_cfg = train_cfg.early_stopping
    callbacks.append(EarlyStopping(
        monitor=str(es_cfg.monitor),
        patience=int(es_cfg.patience),
        mode=str(es_cfg.mode),
        min_delta=float(es_cfg.min_delta),
        verbose=True,
    ))

    # LR Monitor
    callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    # Macro-F1 logger
    callbacks.append(F1ScoreCallback(n_classes=5))

    try:
        callbacks.append(RichProgressBar())
    except Exception:
        pass

    return callbacks

