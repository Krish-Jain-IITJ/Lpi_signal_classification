# LPI Signal Classification & FH Hop Rate Estimation

**DRDO DIA-CoE Electronic Warfare Research Project**

---

## Overview

End-to-end deep learning system for:
1. **5-class LPI signal classification** — Burst, FH-Slow, FH-Fast, Hybrid, Noise
2. **FH hop rate regression** — 10 – 10 000 hops/sec across −20 to +30 dB SNR
3. **Direction Finding integration** — MUSIC/ESPRIT DOA, TDOA/FDOA, Kalman emitter tracker

**Target performance**: ≥ 90 % classification accuracy at SNR ≥ 0 dB; hop-rate MAPE ≤ 10 %.

---

## Project Structure

```
lpi-signal-classification/
├── config/                    # YAML hyper-parameter files
│   ├── base_config.yaml
│   ├── data_config.yaml
│   ├── model_config.yaml
│   └── train_config.yaml
├── data/                      # HDF5 dataset splits (generated)
│   └── splits/
├── src/
│   ├── signal_generation/     # FH, Burst, DSSS, LFM, Hybrid waveforms + SigMF writer
│   ├── preprocessing/         # STFT, WVD, CWT, cyclostationary, normalisation, Dataset
│   ├── features/              # Statistical, instantaneous, hop-rate, spectral features
│   ├── models/
│   │   ├── baseline/          # SVM, Random Forest, XGBoost
│   │   ├── deep_learning/     # CNN1D, CNN2D, ResNet1D, LSTM, Transformer, Conformer
│   │   ├── hop_rate_estimation/ # Regression head, FH detector, Multitask net
│   │   └── ensemble/          # Voting, Stacking ensembles
│   ├── training/              # Trainer, callbacks, schedulers, augmentations, DDP
│   ├── evaluation/            # Metrics, confusion matrix, SNR curve, hop-rate analysis
│   ├── direction_finder/      # DF interface, DOA estimator, TDOA/FDOA, emitter tracker
│   └── utils/                 # Logger, seed, config parser, visualiser
├── scripts/
│   ├── generate_dataset.py    # Dataset synthesis
│   ├── train.py               # Training entry point
│   ├── evaluate.py            # Evaluation on test set
│   └── export_onnx.py         # ONNX export for edge deployment
└── tests/                     # pytest unit + integration tests
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset (tiny mode for testing)
```bash
python scripts/generate_dataset.py --config config/data_config.yaml --tiny
```

### 3. Train the Conformer model
```bash
python scripts/train.py --model conformer
```

### 4. Evaluate
```bash
python scripts/evaluate.py --checkpoint experiments/checkpoints/best.ckpt --model conformer
```

### 5. Export to ONNX
```bash
python scripts/export_onnx.py --checkpoint experiments/checkpoints/best.ckpt --model conformer
```

---

## Models

| Model | Input | Params | Notes |
|---|---|---|---|
| CNN1D | IQ [B,2,N] | ~500 K | Fast inference baseline |
| ResNet1D | IQ [B,2,N] | ~2 M | ResNet-18 1D variant |
| LSTM | IQ [B,2,N] | ~3 M | Bidirectional, sequence model |
| Transformer | IQ [B,2,N] | ~4 M | Patch-based self-attention |
| **Conformer** | IQ + Spec | ~6 M | **Primary model** — dual branch |
| SVM | Hand-crafted features | — | Baseline |
| XGBoost | Hand-crafted features | — | Baseline |
| Voting Ensemble | All DL outputs | — | Soft-vote over all models |

---

## Running Tests
```bash
pytest tests/ -v --tb=short
```

---

## DRDO Deliverables Mapping

| Goal | Deliverable | Module |
|---|---|---|
| 1 | Dataset + classifier ≥ 90% acc | `signal_generation`, `models/deep_learning` |
| 2 | Hop rate estimation ≤ 10% MAPE | `models/hop_rate_estimation`, `preprocessing/time_frequency` |
| 3 | DF integration | `direction_finder` |
| 4 | Real-time inference (< 20 ms) | `models`, `scripts/export_onnx.py` |
| 5 | Evaluation reports | `evaluation` |

---

*Sponsor: DRDO DIA-CoE · TRL 3 · Confidential*
