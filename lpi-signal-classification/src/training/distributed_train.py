# src/training/distributed_train.py
"""
Distributed training launcher for multi-GPU / DDP training.

Purpose:
    Wraps the standard ``train()`` entry point with DDP configuration
    for multi-GPU training on a single node or multi-node HPC clusters.
    Handles NCCL backend, gradient synchronisation, and model sharding.

DRDO Deliverable: Goal 4 — scalable training infrastructure.

Usage:
    # Single-node 4-GPU DDP:
    torchrun --nproc_per_node=4 src/training/distributed_train.py \
        --config config/train_config.yaml --model conformer

    # SLURM multi-node:
    srun python src/training/distributed_train.py --config ...
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.utils.logger import get_logger
from src.utils.seed import seed_everything

log = get_logger(__name__)


def get_ddp_args() -> argparse.Namespace:
    """Parse command-line arguments for DDP launcher."""
    parser = argparse.ArgumentParser(description="LPI DDP training launcher")
    parser.add_argument("--config", type=str, default="config/train_config.yaml",
                        help="Path to train_config.yaml")
    parser.add_argument("--model_config", type=str, default="config/model_config.yaml")
    parser.add_argument("--data_config", type=str, default="config/data_config.yaml")
    parser.add_argument("--model", type=str, default=None,
                        help="Override model name from config (e.g. conformer)")
    parser.add_argument("--devices", type=int, default=None,
                        help="Number of GPUs (overrides config)")
    parser.add_argument("--nodes", type=int, default=1,
                        help="Number of compute nodes")
    parser.add_argument("--strategy", type=str, default="ddp",
                        help="Lightning strategy: ddp, fsdp, deepspeed")
    parser.add_argument("--precision", type=str, default=None,
                        help="Precision: 32, 16-mixed, bf16-mixed")
    parser.add_argument("--find_unused_parameters", action="store_true",
                        help="Enable find_unused_parameters for DDP")
    return parser.parse_args()


def configure_ddp_env() -> None:
    """Set environment variables for optimal DDP performance."""
    # NCCL tuning for LPI dataset sizes
    os.environ.setdefault("NCCL_IB_DISABLE", "0")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "eth0")
    os.environ.setdefault("NCCL_P2P_DISABLE", "0")
    # Avoid OOM from PyTorch memory allocator
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    # For deterministic CuDNN
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    log.debug("DDP environment configured.")


def main() -> None:
    """Main DDP training entry point."""
    args = get_ddp_args()
    configure_ddp_env()

    try:
        import pytorch_lightning as pl
        from src.utils.config_parser import load_config
        from src.training.trainer import build_model, train
    except ImportError as e:
        raise ImportError(f"Missing dependency: {e}. Install with: pip install pytorch-lightning") from e

    train_cfg = load_config(args.config)
    seed_everything(int(train_cfg.seed))

    # Apply CLI overrides
    devices = args.devices if args.devices is not None else int(train_cfg.devices)
    precision = args.precision if args.precision is not None else str(train_cfg.precision)

    log.info("=" * 60)
    log.info("LPI DDP Training")
    log.info("  Strategy  : %s", args.strategy)
    log.info("  Devices   : %d × %d node(s)", devices, args.nodes)
    log.info("  Precision : %s", precision)
    log.info("=" * 60)

    # Configure DDP strategy
    strategy = args.strategy
    if args.strategy == "ddp" and args.find_unused_parameters:
        from pytorch_lightning.strategies import DDPStrategy
        strategy = DDPStrategy(find_unused_parameters=True)

    model_cfg = load_config(args.model_config)
    model = build_model(args.model or str(train_cfg.model), model_cfg, train_cfg)

    from src.preprocessing.dataset import LPIDataModule
    data_cfg = load_config(args.data_config)
    dm = LPIDataModule(
        train_path=data_cfg.dataset.hdf5_train,
        val_path=data_cfg.dataset.hdf5_val,
        test_path=data_cfg.dataset.hdf5_test,
        batch_size=int(train_cfg.batch_size),
        num_workers=int(train_cfg.num_workers),
    )

    from src.training.callbacks import build_callbacks
    callbacks = build_callbacks(train_cfg)

    ckpt_dir = Path(train_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trainer = pl.Trainer(
        max_epochs=int(train_cfg.max_epochs),
        accelerator="gpu",
        devices=devices,
        num_nodes=args.nodes,
        strategy=strategy,
        precision=precision,
        gradient_clip_val=float(train_cfg.gradient_clip_val),
        callbacks=callbacks,
        default_root_dir=str(ckpt_dir),
        log_every_n_steps=int(train_cfg.log_every_n_steps),
        sync_batchnorm=True,          # Critical for DDP with BatchNorm
    )

    trainer.fit(model, datamodule=dm)
    log.info("DDP training complete.")

    # Only rank-0 saves the test results
    if trainer.global_rank == 0:
        trainer.test(model, datamodule=dm)


if __name__ == "__main__":
    main()
