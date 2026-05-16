# lpi-signal-classification/main.py
"""
LPI Signal Classification & FH Hop Rate Estimation
Main entry point for the DRDO DIA-CoE Research Project.

Usage:
    python main.py --mode train --model conformer
    python main.py --mode generate
    python main.py --mode evaluate --checkpoint experiments/checkpoints/best.ckpt
"""

import os
import argparse
from src.utils.logger import get_logger
from src.utils.config_parser import load_config
from src.training.trainer import train
from scripts.generate_dataset import generate_all

log = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="LPI Signal Analysis System")
    parser.add_argument("--mode", type=str, default="train", choices=["generate", "train", "evaluate", "export"],
                        help="Operation mode: generate dataset, train model, evaluate, or export to ONNX")
    parser.add_argument("--config", type=str, default="config/train_config.yaml", help="Path to training config")
    parser.add_argument("--model", type=str, default="conformer", help="Model architecture to use")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint for evaluation/export")
    
    args = parser.parse_args()

    # Load base configurations
    train_cfg = "config/train_config.yaml"
    model_cfg = "config/model_config.yaml"
    data_cfg = "config/data_config.yaml"

    log.info("=" * 60)
    log.info("DRDO DIA-CoE: LPI Signal Analysis System")
    log.info(f"Mode: {args.mode.upper()}")
    log.info("=" * 60)

    if args.mode == "generate":
        log.info("Initiating synthetic signal generation...")
        generate_all(data_cfg)
    
    elif args.mode == "train":
        log.info(f"Starting training pipeline for model: {args.model}")
        train(train_cfg, model_cfg, data_cfg, override_model=args.model)

    elif args.mode == "evaluate":
        if not args.checkpoint:
            log.error("Evaluation mode requires --checkpoint path.")
            return
        log.info(f"Evaluating checkpoint: {args.checkpoint}")
        # Call evaluation logic here
        from scripts.evaluate import run_evaluation
        run_evaluation(args.checkpoint, args.model, data_cfg)

    elif args.mode == "export":
        if not args.checkpoint:
            log.error("Export mode requires --checkpoint path.")
            return
        log.info(f"Exporting {args.model} to ONNX format...")
        from scripts.export_onnx import export
        export(args.checkpoint, args.model)

if __name__ == "__main__":
    main()

