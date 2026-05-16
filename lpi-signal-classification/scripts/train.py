#!/usr/bin/env python
# scripts/train.py
"""Training entry point. Usage: python scripts/train.py --model conformer"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

def main():
    parser = argparse.ArgumentParser(description="LPI Signal Classifier Training")
    parser.add_argument("--train_config",  default="config/train_config.yaml")
    parser.add_argument("--model_config",  default="config/model_config.yaml")
    parser.add_argument("--data_config",   default="config/data_config.yaml")
    parser.add_argument("--model", default=None, help="Override model (conformer/cnn1d/resnet1d/transformer/lstm)")
    args = parser.parse_args()
    from src.training.trainer import train
    train(args.train_config, args.model_config, args.data_config, override_model=args.model)

if __name__ == "__main__":
    main()
