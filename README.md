<div align="center">
  <img src="https://img.shields.io/badge/DRDO-DIA--CoE-blue?style=for-the-badge" alt="DRDO DIA-CoE">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-Lightning-orange?style=for-the-badge&logo=pytorch" alt="PyTorch Lightning">
  
  <br/>
  <h1>📡 LPI Signal Classification & Analysis Suite</h1>
  <p><strong>Advanced deep learning pipeline for tactical Low Probability of Intercept (LPI) signal analysis, direction finding, and real-time visualization.</strong></p>
</div>

<br/>

## 🌌 Overview
This project provides a comprehensive, state-of-the-art laboratory environment for the classification of complex RF signals. Utilizing a dual-branch **Conformer** architecture, it concurrently analyzes raw time-domain I/Q samples and frequency-domain spectrograms to achieve unprecedented accuracy in detecting and tracking highly elusive signal patterns (like Frequency Hopping).

The suite is accompanied by a **Real-Time Scientific Dashboard** that provides live metrics, spectral flux density visualization, and spatial tracking (DOA).

## ✨ Features
* 🧠 **Advanced Neural Architectures**: Built-in support for multiple models, featuring a custom `ConformerLPI` network.
* 📊 **Multi-Domain Analysis**: Fuses 1D (Time) and 2D (Frequency) signal streams for robust inference.
* 🎛️ **Tactical Dashboard**: A highly interactive, dark-themed, and responsive web dashboard for real-time model telemetry.
* 🎚️ **SNR Curriculum Learning**: Custom callbacks to gradually introduce low-SNR samples during training to improve convergence.
* 🛠️ **Modular & Scalable**: Managed seamlessly with `PyTorch Lightning` and configured via cleanly structured YAML files.

## 📂 Project Structure
```text
📦 Lpi_signal_classification
 ┣ 📂 dashboard                 # Real-time web visualization UI (HTML/CSS/JS)
 ┣ 📂 lpi-signal-classification # Core ML/DL codebase
 ┃ ┣ 📂 config                  # YAML configurations (train_config, model_config)
 ┃ ┣ 📂 src                     # Model architectures, callbacks, dataset processing
 ┃ ┣ 📂 scripts                 # Utilities for evaluation and dataset generation
 ┃ ┗ 📜 main.py                 # CLI Entry point for training & generation
 ┗ 📜 README.md                 # Project documentation
```

## 🚀 Quick Start

### 1. Installation
Ensure you have Python 3.10+ installed. Install the requirements inside the `lpi-signal-classification` folder:
```bash
cd lpi-signal-classification
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset
Before training, generate the synthetic HDF5 datasets:
```bash
python main.py --mode generate
```

### 3. Start Training
Train the flagship Conformer model:
```bash
python main.py --mode train --model conformer
```

### 4. Launch the Telemetry Dashboard
In a new terminal window, serve the real-time visualization dashboard:
```bash
cd dashboard
python -m http.server 8000
```
Then navigate to `http://localhost:8000` in your web browser.

## 🧠 Model Architecture (The Conformer)
The flagship model processes signal data through two simultaneous branches:
1. **IQ Branch**: Processes raw complex I/Q samples using a 1D Convolution stem followed by sequence-aware **Transformer/Conformer blocks**.
2. **Spectrogram Branch**: Processes the Short-Time Fourier Transform (STFT) representation using standard 2D Convolution layers.
These features are fused and passed through a multi-class linear head to classify the signal.

## 🤝 Contribution
Contributions are welcome. Please ensure that all new model architectures are added to `config/model_config.yaml` and registered properly within the `src.models` factory.

---
*Developed for advanced SIGINT tracking and analytical research.*
