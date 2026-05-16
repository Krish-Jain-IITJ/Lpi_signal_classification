#!/usr/bin/env python
# scripts/evaluate.py
"""Evaluate a trained checkpoint on the test set."""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
from pathlib import Path
from src.utils.logger import get_logger
from src.utils.config_parser import load_config
from src.evaluation.metrics import full_report, format_report
from src.evaluation.snr_vs_accuracy import evaluate_snr_sweep, plot_snr_accuracy
from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.hop_rate_error_analysis import collect_hop_predictions, error_breakdown
log = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model",      default="conformer")
    parser.add_argument("--data_config",  default="config/data_config.yaml")
    parser.add_argument("--model_config", default="config/model_config.yaml")
    parser.add_argument("--train_config", default="config/train_config.yaml")
    parser.add_argument("--out_dir",    default="exports/eval")
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = load_config(args.train_config)
    model_cfg  = load_config(args.model_config)
    data_cfg   = load_config(args.data_config)

    from src.training.trainer import build_model
    model = build_model(args.model, model_cfg, train_cfg)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    log.info("Loaded checkpoint: %s", args.checkpoint)

    from src.preprocessing.dataset import LPIDataModule
    dm = LPIDataModule(train_path=data_cfg.dataset.hdf5_train,
                       val_path=data_cfg.dataset.hdf5_val,
                       test_path=data_cfg.dataset.hdf5_test,
                       batch_size=64, num_workers=0)
    dm.setup("test")
    loader = dm.test_dataloader()

    # Full benchmark
    from src.evaluation.benchmark import benchmark_model
    result = benchmark_model(model, loader, args.model, device)
    import json
    with open(out_dir / "results.json", "w") as f:
        json.dump({k: v for k, v in result.items() if not isinstance(v, (list, dict)) or k in ("hop_rate",)}, f, indent=2)

    # SNR curve
    snr_results = evaluate_snr_sweep(model, loader, device=device)
    plot_snr_accuracy(snr_results, save_path=str(out_dir / "snr_accuracy.png"))

    log.info("Evaluation complete. Results in %s", out_dir)

def run_evaluation(checkpoint: str, model_name: str, data_config: str):
    """Programmatic entry point for evaluation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_cfg = load_config("config/train_config.yaml")
    model_cfg = load_config("config/model_config.yaml")
    data_cfg = load_config(data_config)

    from src.training.trainer import build_model
    model = build_model(model_name, model_cfg, train_cfg)
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    log.info("Loaded checkpoint for evaluation: %s", checkpoint)

    from src.preprocessing.dataset import LPIDataModule
    dm = LPIDataModule(train_path=data_cfg.dataset.hdf5_train,
                       val_path=data_cfg.dataset.hdf5_val,
                       test_path=data_cfg.dataset.hdf5_test,
                       batch_size=64, num_workers=0)
    dm.setup("test")
    loader = dm.test_dataloader()

    from src.evaluation.benchmark import benchmark_model
    benchmark_model(model, loader, model_name, device)
    log.info("Evaluation complete.")


if __name__ == "__main__":
    main()

