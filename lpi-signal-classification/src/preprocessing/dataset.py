# src/preprocessing/dataset.py
"""
PyTorch Dataset and LightningDataModule for the LPI signal dataset.

Purpose:
    Wraps HDF5 split files (train/val/test) in a PyTorch Dataset and a
    PyTorch Lightning DataModule, providing on-the-fly STFT spectrogram
    computation, SNR filtering, and augmentation pipeline integration.

DRDO Deliverable: Goal 1 & 4 — training pipeline (preprocessing module).

Inputs:  HDF5 files with keys: iq_samples, labels, hop_rates, snr_db.
Outputs: batch dict {iq, spectrogram, label, hop_rate, snr_db}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.preprocessing.normalization import normalize_iq
from src.preprocessing.time_frequency.stft import STFTTransform
from src.utils.logger import get_logger

log = get_logger(__name__)


class LPIDataset(Dataset):
    """PyTorch Dataset for the LPI signal HDF5 files.

    Parameters
    ----------
    hdf5_path:
        Path to HDF5 file with datasets: ``iq_samples``, ``labels``,
        ``hop_rates``, ``snr_db``.
    stft:
        :class:`STFTTransform` instance for on-the-fly spectrogram
        computation.  If *None*, spectrograms are not included in the batch.
    snr_min:
        Minimum SNR (dB) filter (inclusive).  *None* = no lower bound.
    snr_max:
        Maximum SNR (dB) filter (inclusive).  *None* = no upper bound.
    normalize:
        If *True*, apply :func:`normalize_iq` to each IQ sample.
    transform:
        Optional callable applied to the ``iq`` tensor after normalisation.
    """

    def __init__(
        self,
        hdf5_path: str,
        stft: Optional[STFTTransform] = None,
        snr_min: Optional[float] = None,
        snr_max: Optional[float] = None,
        normalize: bool = True,
        transform=None,
    ) -> None:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("h5py required: pip install h5py") from exc

        import h5py as h5

        self.path = Path(hdf5_path)
        self.stft = stft if stft is not None else STFTTransform()
        self.normalize = normalize
        self.transform = transform

        # Load everything into memory for fast access
        with h5.File(self.path, "r") as f:
            iq_raw = f["iq_samples"][:]        # [N, samples] complex64
            labels_raw = f["labels"][:]        # [N,] int
            hop_rates_raw = f["hop_rates"][:]  # [N,] float32
            snr_db_raw = f["snr_db"][:]        # [N,] float32

        # SNR filtering
        mask = np.ones(len(labels_raw), dtype=bool)
        if snr_min is not None:
            mask &= snr_db_raw >= snr_min
        if snr_max is not None:
            mask &= snr_db_raw <= snr_max

        self.iq = iq_raw[mask].astype(np.complex64)
        self.labels = labels_raw[mask].astype(np.int64)
        self.hop_rates = hop_rates_raw[mask].astype(np.float32)
        self.snr_db = snr_db_raw[mask].astype(np.float32)

        log.info(
            "LPIDataset loaded: %d samples from %s (SNR filter: [%s, %s] dB)",
            len(self.iq), self.path.name,
            snr_min if snr_min is not None else "-∞",
            snr_max if snr_max is not None else "+∞",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        iq = self.iq[idx]
        if self.normalize:
            iq = normalize_iq(iq)

        # IQ → [2, N] tensor (real + imag channels)
        iq_tensor = torch.from_numpy(
            np.stack([iq.real, iq.imag], axis=0)
        ).float()  # [2, N]

        # Spectrogram → [1, F, T] tensor
        spec = self.stft.compute(iq)
        spec_tensor = torch.from_numpy(spec).unsqueeze(0).float()  # [1, F, T]

        if self.transform is not None:
            iq_tensor = self.transform(iq_tensor)

        return {
            "iq": iq_tensor,
            "spectrogram": spec_tensor,
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "hop_rate": torch.tensor(self.hop_rates[idx], dtype=torch.float),
            "snr_db": torch.tensor(self.snr_db[idx], dtype=torch.float),
        }


try:
    import pytorch_lightning as pl

    class LPIDataModule(pl.LightningDataModule):
        """PyTorch Lightning DataModule wrapping train/val/test LPI splits.

        Parameters
        ----------
        train_path, val_path, test_path:
            HDF5 file paths for each split.
        batch_size:
            Batch size for all DataLoaders.
        num_workers:
            DataLoader worker processes.
        stft_kwargs:
            Keyword arguments forwarded to :class:`STFTTransform`.
        snr_filter_train:
            ``(snr_min, snr_max)`` filter applied to the training set only.
        """

        def __init__(
            self,
            train_path: str,
            val_path: str,
            test_path: str,
            batch_size: int = 64,
            num_workers: int = 4,
            stft_kwargs: Optional[dict] = None,
            snr_filter_train: Optional[Tuple[float, float]] = None,
        ) -> None:
            super().__init__()
            self.train_path = train_path
            self.val_path = val_path
            self.test_path = test_path
            self.batch_size = batch_size
            self.num_workers = num_workers
            self.stft_kwargs = stft_kwargs or {}
            self.snr_filter_train = snr_filter_train

            self._stft = STFTTransform(**self.stft_kwargs)
            self._train_ds: Optional[LPIDataset] = None
            self._val_ds: Optional[LPIDataset] = None
            self._test_ds: Optional[LPIDataset] = None

        def setup(self, stage: Optional[str] = None) -> None:
            snr_min, snr_max = (
                self.snr_filter_train if self.snr_filter_train else (None, None)
            )
            if stage in ("fit", None):
                self._train_ds = LPIDataset(
                    self.train_path, stft=self._stft,
                    snr_min=snr_min, snr_max=snr_max,
                )
                self._val_ds = LPIDataset(self.val_path, stft=self._stft)
            if stage in ("test", None):
                self._test_ds = LPIDataset(self.test_path, stft=self._stft)

        def train_dataloader(self) -> DataLoader:
            return DataLoader(
                self._train_ds,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=True,
            )

        def val_dataloader(self) -> DataLoader:
            return DataLoader(
                self._val_ds,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )

        def test_dataloader(self) -> DataLoader:
            return DataLoader(
                self._test_ds,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )

except ImportError:
    log.warning("pytorch_lightning not installed — LPIDataModule unavailable.")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import tempfile, h5py as h5

    rng = np.random.default_rng(42)
    N_SAMPLES = 20
    IQ_LEN = 1024

    iq_data = (
        rng.standard_normal((N_SAMPLES, IQ_LEN)).astype(np.float32)
        + 1j * rng.standard_normal((N_SAMPLES, IQ_LEN)).astype(np.float32)
    ).astype(np.complex64)
    labels = rng.integers(0, 5, N_SAMPLES).astype(np.int64)
    hop_rates = rng.uniform(0, 1000, N_SAMPLES).astype(np.float32)
    snr_db = rng.uniform(-10, 20, N_SAMPLES).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
        tmp_path = tmp.name

    with h5.File(tmp_path, "w") as f:
        f.create_dataset("iq_samples", data=iq_data)
        f.create_dataset("labels", data=labels)
        f.create_dataset("hop_rates", data=hop_rates)
        f.create_dataset("snr_db", data=snr_db)

    stft = STFTTransform(n_fft=64, hop_length=16)
    ds = LPIDataset(tmp_path, stft=stft, snr_min=-5.0)
    log.info("Dataset size (SNR ≥ -5 dB): %d", len(ds))
    assert len(ds) > 0

    sample = ds[0]
    assert sample["iq"].shape[0] == 2
    assert sample["spectrogram"].shape[0] == 1
    assert sample["label"].dtype == torch.long

    import os; os.unlink(tmp_path)
    print("dataset.py self-test: OK")
