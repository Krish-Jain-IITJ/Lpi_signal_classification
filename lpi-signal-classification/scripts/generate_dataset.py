#!/usr/bin/env python
# scripts/generate_dataset.py
"""
Dataset generation script: synthesises and writes the full LPI dataset to HDF5.

Usage:
    python scripts/generate_dataset.py --config config/data_config.yaml --out data/splits
"""
from __future__ import annotations
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import h5py, numpy as np
from pathlib import Path
from tqdm import tqdm
from src.utils.logger import get_logger
from src.utils.seed import seed_everything
from src.utils.config_parser import load_config
from src.signal_generation.fh_generator import FHGenerator
from src.signal_generation.burst_generator import BurstGenerator
from src.signal_generation.lpi_waveforms import generate_hybrid
from src.signal_generation.channel_model import ChannelModel

log = get_logger(__name__)


def generate_split(rng, gen_cfg, channel: ChannelModel, n_per_class: dict, snr_ranges: dict):
    """Generate one dataset split, returns (iq_array, labels, hop_rates, snr_db)."""
    all_iq, all_labels, all_hr, all_snr = [], [], [], []
    fs = float(gen_cfg.fs_default)
    dur = float(gen_cfg.sample_duration)
    N = int(fs * dur)

    for cls, n in n_per_class.items():
        snr_min, snr_max = snr_ranges[cls]
        for _ in tqdm(range(n), desc=f"Class {cls}", leave=False):
            if cls == "Burst":
                gen = BurstGenerator(fs=fs, total_duration=dur, rng=rng)
                iq, meta = gen.generate()
                hr = 0.0; label = 0
            elif cls == "FH_Slow":
                gen = FHGenerator(fs=fs, duration=dur, rng=rng)
                iq, meta = gen.generate_slow_fh()
                hr = meta["hop_rate"]; label = 1
            elif cls == "FH_Fast":
                gen = FHGenerator(fs=fs, duration=dur, rng=rng)
                iq, meta = gen.generate_fast_fh()
                hr = meta["hop_rate"]; label = 2
            elif cls == "Hybrid":
                iq, meta = generate_hybrid(fs=fs, duration=dur, seed=int(rng.integers(1e9)))
                hr = meta["hop_rate"]; label = 3
            else:  # Noise
                iq = (rng.standard_normal(N) + 1j*rng.standard_normal(N)).astype(np.complex64) * 0.01
                hr = 0.0; label = 4

            # Channel + AWGN
            snr_db = float(rng.uniform(snr_min, snr_max))
            iq_noisy, _ = channel.add_awgn(iq, snr_db=snr_db)
            all_iq.append(iq_noisy)
            all_labels.append(label)
            all_hr.append(hr)
            all_snr.append(snr_db)

    idx = rng.permutation(len(all_labels))
    return (np.stack(all_iq)[idx], np.array(all_labels)[idx],
            np.array(all_hr, dtype=np.float32)[idx], np.array(all_snr, dtype=np.float32)[idx])


def write_hdf5(path, iq, labels, hop_rates, snr_db):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("iq_samples", data=iq, compression="gzip", compression_opts=4)
        f.create_dataset("labels", data=labels)
        f.create_dataset("hop_rates", data=hop_rates)
        f.create_dataset("snr_db", data=snr_db)
    log.info("Wrote %d samples → %s", len(labels), path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/data_config.yaml")
    parser.add_argument("--out", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tiny", action="store_true", help="Generate tiny dataset for testing")
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed)
    channel = ChannelModel(rng=rng)
    gen_cfg = cfg.signal_parameters

    SCALE = 100 if args.tiny else 1
    n_per_class = {
        "Burst":   max(10, cfg.dataset.n_burst   // SCALE),
        "FH_Slow": max(10, cfg.dataset.n_fh_slow // SCALE),
        "FH_Fast": max(10, cfg.dataset.n_fh_fast // SCALE),
        "Hybrid":  max(5,  cfg.dataset.n_hybrid  // SCALE),
        "Noise":   max(5,  cfg.dataset.n_noise   // SCALE),
    }
    snr_ranges = {
        "Burst":   cfg.dataset.snr_range_burst,
        "FH_Slow": cfg.dataset.snr_range_fh_slow,
        "FH_Fast": cfg.dataset.snr_range_fh_fast,
        "Hybrid":  cfg.dataset.snr_range_hybrid,
        "Noise":   [0.0, 0.0],
    }

    log.info("Generating dataset (%s mode)...", "TINY" if args.tiny else "FULL")
    log.info("Samples per class: %s", n_per_class)

    total = sum(n_per_class.values())
    iq_all, lbl_all, hr_all, snr_all = generate_split(rng, gen_cfg, channel, n_per_class, snr_ranges)

    # Split
    tr = int(cfg.dataset.train_ratio * total)
    vl = int(cfg.dataset.val_ratio * total)
    out = Path(args.out)

    write_hdf5(out / "train.h5", iq_all[:tr], lbl_all[:tr], hr_all[:tr], snr_all[:tr])
    write_hdf5(out / "val.h5",   iq_all[tr:tr+vl], lbl_all[tr:tr+vl], hr_all[tr:tr+vl], snr_all[tr:tr+vl])
    write_hdf5(out / "test.h5",  iq_all[tr+vl:],   lbl_all[tr+vl:],   hr_all[tr+vl:],   snr_all[tr+vl:])
    log.info("Dataset generation complete.")


def generate_all(config_path: str, out_dir: str = "data/splits", tiny: bool = False):
    """Programmatic entry point for dataset generation."""
    seed = 42
    seed_everything(seed)
    cfg = load_config(config_path)
    rng = np.random.default_rng(seed)
    channel = ChannelModel(rng=rng)
    gen_cfg = cfg.signal_parameters

    SCALE = 100 if tiny else 1
    n_per_class = {
        "Burst":   max(10, cfg.dataset.n_burst   // SCALE),
        "FH_Slow": max(10, cfg.dataset.n_fh_slow // SCALE),
        "FH_Fast": max(10, cfg.dataset.n_fh_fast // SCALE),
        "Hybrid":  max(5,  cfg.dataset.n_hybrid  // SCALE),
        "Noise":   max(5,  cfg.dataset.n_noise   // SCALE),
    }
    snr_ranges = {
        "Burst":   cfg.dataset.snr_range_burst,
        "FH_Slow": cfg.dataset.snr_range_fh_slow,
        "FH_Fast": cfg.dataset.snr_range_fh_fast,
        "Hybrid":  cfg.dataset.snr_range_hybrid,
        "Noise":   [0.0, 0.0],
    }

    log.info("Generating dataset (%s mode)...", "TINY" if tiny else "FULL")
    total = sum(n_per_class.values())
    iq_all, lbl_all, hr_all, snr_all = generate_split(rng, gen_cfg, channel, n_per_class, snr_ranges)

    tr = int(cfg.dataset.train_ratio * total)
    vl = int(cfg.dataset.val_ratio * total)
    out = Path(out_dir)

    write_hdf5(out / "train.h5", iq_all[:tr], lbl_all[:tr], hr_all[:tr], snr_all[:tr])
    write_hdf5(out / "val.h5",   iq_all[tr:tr+vl], lbl_all[tr:tr+vl], hr_all[tr:tr+vl], snr_all[tr:tr+vl])
    write_hdf5(out / "test.h5",  iq_all[tr+vl:],   lbl_all[tr+vl:],   hr_all[tr+vl:],   snr_all[tr+vl:])
    log.info("Dataset generation complete.")


if __name__ == "__main__":
    main()

