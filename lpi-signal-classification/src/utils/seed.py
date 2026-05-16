# src/utils/seed.py
"""
Global reproducibility seeding utility.

Purpose:
    Sets random seeds for Python random, NumPy, PyTorch (CPU + CUDA), and
    optionally enables PyTorch deterministic mode.  Call once at the start of
    every script / training run.

DRDO Deliverable: Reproducibility infrastructure (all modules).
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

from src.utils.logger import get_logger

log = get_logger(__name__)


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Set all random seeds for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed value.
    deterministic:
        If *True*, enables ``torch.use_deterministic_algorithms(True)`` which
        may slow training but guarantees bit-identical results across runs.
        Note: some CUDA ops have no deterministic implementation; those will
        raise ``RuntimeError`` if this flag is set.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    except ImportError:
        log.warning("PyTorch not installed — skipping torch seed.")

    log.info("Global seed set to %d (deterministic=%s)", seed, deterministic)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    seed_everything(42, deterministic=True)
    import numpy as np
    a = np.random.rand(5)
    seed_everything(42, deterministic=True)
    b = np.random.rand(5)
    assert np.allclose(a, b), "Seeding failed!"
    print("Reproducibility check passed:", a)
