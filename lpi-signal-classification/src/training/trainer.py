# src/training/trainer.py
"""
PyTorch Lightning training orchestrator for LPI classifiers.

Purpose:
    Provides a single ``train()`` function that instantiates a model,
    data module, callbacks, and PyTorch Lightning Trainer from YAML config
    objects, runs training, and optionally logs to MLflow / Weights & Biases.

DRDO Deliverable: Goal 1 & 4 — training pipeline.

Usage:
    python scripts/train.py --config config/train_config.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger
from src.utils.seed import seed_everything
from src.utils.config_parser import Config, load_config

log = get_logger(__name__)


def build_model(model_name: str, model_cfg: Config, train_cfg: Config):
    """Instantiate a Lightning model by name from config.

    Parameters
    ----------
    model_name: Key from model_config.yaml (e.g. "conformer", "cnn1d").
    model_cfg:  Parsed model_config.yaml Config object.
    train_cfg:  Parsed train_config.yaml Config object.

    Returns
    -------
    pl.LightningModule
    """
    name = model_name.lower()
    opt_cfg = train_cfg.optimizer
    lr = float(opt_cfg.lr)
    wd = float(opt_cfg.weight_decay)

    if name == "conformer":
        from src.models.deep_learning.conformer import ConformerLPI
        cfg = model_cfg.conformer
        return ConformerLPI(
            d_model=int(cfg.d_model),
            n_conformer_blocks=int(cfg.n_conformer_blocks),
            nhead=int(cfg.nhead),
            conv_kernel_size=int(cfg.conv_kernel_size),
            ff_expansion=int(cfg.ff_expansion),
            dropout=float(cfg.dropout),
            n_classes=int(model_cfg.n_classes),
            lr=lr, weight_decay=wd,
        )
    elif name == "cnn1d":
        from src.models.deep_learning.cnn1d import CNN1DClassifier
        cfg = model_cfg.cnn1d
        return CNN1DClassifier(
            filters=tuple(cfg.filters),
            kernel_sizes=tuple(cfg.kernel_sizes),
            dropout=float(cfg.dropout),
            fc_hidden=int(cfg.fc_hidden),
            n_classes=int(model_cfg.n_classes),
            lr=lr, weight_decay=wd,
        )
    elif name == "cnn2d":
        from src.models.deep_learning.cnn2d import CNN2DClassifier
        cfg = model_cfg.cnn2d
        return CNN2DClassifier(
            filters=tuple(cfg.filters),
            dropout=float(cfg.dropout),
            fc_hidden=int(cfg.fc_hidden),
            n_classes=int(model_cfg.n_classes),
            lr=lr, weight_decay=wd,
        )
    elif name == "resnet1d":
        from src.models.deep_learning.resnet1d import ResNet1DClassifier
        cfg = model_cfg.resnet1d
        return ResNet1DClassifier(
            base_filters=int(cfg.base_filters),
            n_blocks=list(cfg.n_blocks),
            dropout=float(cfg.dropout),
            n_classes=int(model_cfg.n_classes),
            lr=lr, weight_decay=wd,
        )
    elif name == "transformer":
        from src.models.deep_learning.transformer import TransformerClassifier
        cfg = model_cfg.transformer
        return TransformerClassifier(
            d_model=int(cfg.d_model),
            nhead=int(cfg.nhead),
            num_encoder_layers=int(cfg.num_encoder_layers),
            dropout=float(cfg.dropout),
            n_classes=int(model_cfg.n_classes),
            lr=lr, weight_decay=wd,
        )
    elif name == "lstm":
        from src.models.deep_learning.lstm_classifier import LSTMClassifier
        cfg = model_cfg.lstm
        return LSTMClassifier(
            hidden_size=int(cfg.hidden_size),
            num_layers=int(cfg.num_layers),
            bidirectional=bool(cfg.bidirectional),
            dropout=float(cfg.dropout),
            n_classes=int(model_cfg.n_classes),
            lr=lr, weight_decay=wd,
        )
    elif name == "multitask":
        from src.models.hop_rate_estimation.multitask_net import MultitaskNet
        cfg = model_cfg.multitask
        return MultitaskNet(
            backbone_name=str(cfg.backbone),
            n_classes=int(model_cfg.n_classes),
            alpha=float(cfg.alpha),
            beta=float(cfg.beta),
            lr=lr, weight_decay=wd,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name!r}")


def train(
    train_cfg_path: str = "config/train_config.yaml",
    model_cfg_path: str = "config/model_config.yaml",
    data_cfg_path: str = "config/data_config.yaml",
    override_model: Optional[str] = None,
) -> None:
    """Main training entry point.

    Parameters
    ----------
    train_cfg_path: Path to training YAML config.
    model_cfg_path: Path to model YAML config.
    data_cfg_path:  Path to data YAML config.
    override_model: If provided, overrides the model name in train_cfg.
    """
    try:
        import pytorch_lightning as pl
    except ImportError:
        raise ImportError("pytorch-lightning required: pip install pytorch-lightning")

    train_cfg = load_config(train_cfg_path)
    model_cfg = load_config(model_cfg_path)
    data_cfg = load_config(data_cfg_path)

    seed_everything(int(train_cfg.seed))

    model_name = override_model or train_cfg.model
    log.info("=" * 60)
    log.info("LPI Signal Classification — Training Run")
    log.info("  Model:      %s", model_name)
    log.info("  Experiment: %s", train_cfg.experiment_name)
    log.info("  Epochs:     %d", int(train_cfg.max_epochs))
    log.info("  Batch size: %d", int(train_cfg.batch_size))
    log.info("=" * 60)

    # ── Model ─────────────────────────────────────────────────────────── #
    model = build_model(model_name, model_cfg, train_cfg)

    # ── DataModule ────────────────────────────────────────────────────── #
    from src.preprocessing.dataset import LPIDataModule
    from src.preprocessing.time_frequency.stft import STFTTransform

    dc = data_cfg.preprocessing
    stft_kw = dict(
        n_fft=int(dc.n_fft),
        hop_length=int(dc.hop_length),
        win_length=int(dc.win_length),
        window=str(dc.window),
        log_magnitude=bool(dc.log_magnitude),
    )
    dm = LPIDataModule(
        train_path=data_cfg.dataset.hdf5_train,
        val_path=data_cfg.dataset.hdf5_val,
        test_path=data_cfg.dataset.hdf5_test,
        batch_size=int(train_cfg.batch_size),
        num_workers=int(train_cfg.num_workers),
        stft_kwargs=stft_kw,
    )

    # ── Callbacks ─────────────────────────────────────────────────────── #
    from src.training.callbacks import build_callbacks
    callbacks = build_callbacks(train_cfg)

    # ── Logger ────────────────────────────────────────────────────────── #
    loggers = []
    if train_cfg.mlflow.enabled:
        try:
            from pytorch_lightning.loggers import MLFlowLogger
            loggers.append(MLFlowLogger(
                experiment_name=str(train_cfg.mlflow.experiment_name),
                tracking_uri=str(train_cfg.mlflow.tracking_uri),
            ))
        except Exception as e:
            log.warning("MLflow logger init failed: %s", e)

    # ── Trainer ───────────────────────────────────────────────────────── #
    ckpt_dir = Path(train_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trainer = pl.Trainer(
        max_epochs=int(train_cfg.max_epochs),
        accelerator=str(train_cfg.accelerator),
        devices=int(train_cfg.devices),
        precision=str(train_cfg.precision),
        gradient_clip_val=float(train_cfg.gradient_clip_val),
        callbacks=callbacks,
        logger=loggers or True,
        log_every_n_steps=int(train_cfg.log_every_n_steps),
        default_root_dir=str(ckpt_dir),
    )

    log.info("Starting training...")
    trainer.fit(
        model, datamodule=dm,
        ckpt_path=train_cfg.resume_from if train_cfg.resume_from else None,
    )

    log.info("Training complete.  Best checkpoint: %s",
             callbacks[0].best_model_path if callbacks else "N/A")

    # ── Test ──────────────────────────────────────────────────────────── #
    log.info("Running test evaluation...")
    trainer.test(model, datamodule=dm)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    train_cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config/train_config.yaml"
    train(train_cfg_path)
