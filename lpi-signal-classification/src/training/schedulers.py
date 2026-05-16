# src/training/schedulers.py
"""
Learning rate scheduler utilities.

Purpose:
    Provides a factory function ``build_scheduler`` that returns the
    appropriate PyTorch scheduler + its Lightning config dict from a
    train_config.yaml object.  Also implements a custom
    WarmupCosineAnnealingLR for research experiments.

DRDO Deliverable: Goal 1 & 4 — training pipeline utilities.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingWarmRestarts,
    OneCycleLR,
    ReduceLROnPlateau,
    StepLR,
    _LRScheduler,
)

from src.utils.logger import get_logger
from src.utils.config_parser import Config

log = get_logger(__name__)


class WarmupCosineAnnealingLR(_LRScheduler):
    """Cosine annealing LR with a linear warm-up phase.

    Parameters
    ----------
    optimizer:      PyTorch optimizer.
    warmup_steps:   Number of warm-up steps (linear ramp from 0 → base_lr).
    total_steps:    Total training steps.
    eta_min:        Minimum learning rate after annealing.
    last_epoch:     Starting step (for resuming).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        eta_min: float = 1e-6,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):  # type: ignore[override]
        step = self.last_epoch
        if step < self.warmup_steps:
            scale = float(step + 1) / float(max(1, self.warmup_steps))
        else:
            progress = float(step - self.warmup_steps) / float(
                max(1, self.total_steps - self.warmup_steps)
            )
            scale = max(0.0,
                0.5 * (1.0 + math.cos(math.pi * progress))
            )
            # Rescale to [eta_min/base_lr, 1]
        return [
            self.eta_min + (base_lr - self.eta_min) * scale
            for base_lr in self.base_lrs
        ]


def build_scheduler(
    optimizer: Optimizer,
    train_cfg: Config,
    steps_per_epoch: int = 1,
) -> Dict[str, Any]:
    """Factory: build a scheduler dict for Lightning ``configure_optimizers``.

    Parameters
    ----------
    optimizer:       Configured PyTorch optimizer.
    train_cfg:       Parsed train_config.yaml.
    steps_per_epoch: Number of optimiser steps per epoch (for step-based
                     schedulers like OneCycleLR).

    Returns
    -------
    dict conforming to Lightning's ``lr_scheduler`` spec:
        ``{"scheduler": ..., "interval": ..., "monitor": ...}``
    """
    sched_cfg = train_cfg.scheduler
    name = str(sched_cfg.name)

    if name == "CosineAnnealingWarmRestarts":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=int(sched_cfg.T_0),
            T_mult=int(sched_cfg.T_mult),
            eta_min=float(sched_cfg.eta_min),
        )
        return {"scheduler": scheduler, "interval": "epoch"}

    elif name == "WarmupCosineAnnealing":
        total_steps = int(train_cfg.max_epochs) * steps_per_epoch
        warmup = int(getattr(sched_cfg, "warmup_epochs", 5)) * steps_per_epoch
        scheduler = WarmupCosineAnnealingLR(
            optimizer,
            warmup_steps=warmup,
            total_steps=total_steps,
            eta_min=float(sched_cfg.eta_min),
        )
        return {"scheduler": scheduler, "interval": "step"}

    elif name == "OneCycleLR":
        max_lr = float(train_cfg.optimizer.lr) * 10
        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=int(train_cfg.max_epochs) * steps_per_epoch,
            pct_start=0.3,
        )
        return {"scheduler": scheduler, "interval": "step"}

    elif name == "ReduceLROnPlateau":
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", patience=5, factor=0.5, min_lr=1e-7,
        )
        return {"scheduler": scheduler, "interval": "epoch",
                "monitor": "val_f1", "frequency": 1}

    elif name == "StepLR":
        scheduler = StepLR(optimizer, step_size=20, gamma=0.5)
        return {"scheduler": scheduler, "interval": "epoch"}

    else:
        raise ValueError(f"Unknown scheduler: {name!r}")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    opt = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=1e-3)
    sched = WarmupCosineAnnealingLR(opt, warmup_steps=100, total_steps=1000, eta_min=1e-6)
    lrs = []
    for _ in range(1000):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[0] < 1e-3, "Warm-up should start below base LR"
    assert lrs[-1] < lrs[50], "Should anneal toward eta_min"
    log.info("WarmupCosineAnnealing: lr[0]=%.2e lr[100]=%.2e lr[-1]=%.2e",
             lrs[0], lrs[100], lrs[-1])
    print("schedulers.py self-test: OK")
