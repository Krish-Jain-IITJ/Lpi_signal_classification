# src/signal_generation/sigmf_writer.py
"""
SigMF v1.0 file writer and reader for LPI signal datasets.

Purpose:
    Writes .sigmf-data (raw IQ binary) and .sigmf-meta (JSON metadata) file
    pairs from numpy arrays, following the SigMF v1.0 specification.
    Also provides a reader method for loading these pairs back.

DRDO Deliverable: Goal 1 — interoperable dataset storage (signal_generation).

Reference: https://github.com/sigmf/SigMF/blob/sigmf-v1.x/sigmf-spec.md

Inputs:  IQ samples (complex64 ndarray) + metadata dict.
Outputs: .sigmf-data + .sigmf-meta file pair on disk.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from src.utils.logger import get_logger

log = get_logger(__name__)

ComplexArray = NDArray[np.complex64]
Metadata = Dict


class SigMFWriter:
    """Read and write SigMF v1.0 file pairs.

    Parameters
    ----------
    author:
        Author name embedded in the meta file.
    hw:
        Hardware description string.
    """

    SIGMF_VERSION = "1.0.0"
    DATATYPE = "cf32_le"     # complex float32 little-endian

    def __init__(
        self,
        author: str = "DRDO DIA-CoE LPI Project",
        hw: str = "Simulated",
    ) -> None:
        self.author = author
        self.hw = hw

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #

    def write(
        self,
        iq: ComplexArray,
        metadata: Metadata,
        base_path: str,
        overwrite: bool = True,
    ) -> Tuple[Path, Path]:
        """Write IQ samples and metadata to a SigMF file pair.

        Parameters
        ----------
        iq:
            Complex64 IQ array, shape ``[N,]``.
        metadata:
            Project metadata dict (signal_class, hop_rate, snr_db, etc.).
        base_path:
            Base path without extension.  Files will be named
            ``<base_path>.sigmf-data`` and ``<base_path>.sigmf-meta``.
        overwrite:
            If *False* and files exist, raises :class:`FileExistsError`.

        Returns
        -------
        data_path : Path
        meta_path : Path
        """
        iq = np.asarray(iq, dtype=np.complex64)
        base = Path(base_path)
        base.parent.mkdir(parents=True, exist_ok=True)
        data_path = base.with_suffix(".sigmf-data")
        meta_path = base.with_suffix(".sigmf-meta")

        if not overwrite:
            if data_path.exists() or meta_path.exists():
                raise FileExistsError(f"SigMF files already exist: {base}")

        # Write binary IQ data (interleaved I/Q float32 LE)
        iq_interleaved = np.empty(len(iq) * 2, dtype=np.float32)
        iq_interleaved[0::2] = iq.real
        iq_interleaved[1::2] = iq.imag
        iq_interleaved.tofile(data_path)

        # Build SigMF meta document
        meta_doc = self._build_meta(iq, metadata)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_doc, f, indent=2)

        log.debug("SigMF written: %s", base)
        return data_path, meta_path

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #

    @staticmethod
    def load(path: str) -> Tuple[ComplexArray, Metadata]:
        """Load a SigMF file pair.

        Parameters
        ----------
        path:
            Path to either the ``.sigmf-data`` or ``.sigmf-meta`` file,
            or the base path without extension.

        Returns
        -------
        iq : ComplexArray  [N,]
        metadata : dict   (SigMF global + annotations + project extension)
        """
        base = Path(path).with_suffix("")
        data_path = base.with_suffix(".sigmf-data")
        meta_path = base.with_suffix(".sigmf-meta")

        if not data_path.exists():
            raise FileNotFoundError(f"SigMF data file not found: {data_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"SigMF meta file not found: {meta_path}")

        raw = np.fromfile(data_path, dtype=np.float32)
        iq = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)

        with open(meta_path, "r", encoding="utf-8") as f:
            meta_doc = json.load(f)

        # Flatten metadata for project use
        global_meta = meta_doc.get("global", {})
        annotations = meta_doc.get("annotations", [{}])
        project_ext = annotations[0].get("lpi:metadata", {}) if annotations else {}

        metadata: Metadata = {**global_meta, **project_ext}
        log.debug("SigMF loaded: %s (%d samples)", base, len(iq))
        return iq, metadata

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    def _build_meta(self, iq: ComplexArray, metadata: Metadata) -> dict:
        fs = float(metadata.get("fs", 10e6))
        carrier_freq = float(metadata.get("carrier_freq", 0.0))
        return {
            "global": {
                "core:datatype": self.DATATYPE,
                "core:sample_rate": fs,
                "core:version": self.SIGMF_VERSION,
                "core:author": self.author,
                "core:hw": self.hw,
                "core:description": "LPI signal dataset — DRDO DIA-CoE",
                "core:datetime": datetime.now(timezone.utc).isoformat(),
                "core:num_samples": int(len(iq)),
            },
            "captures": [
                {
                    "core:sample_start": 0,
                    "core:frequency": carrier_freq,
                }
            ],
            "annotations": [
                {
                    "core:sample_start": 0,
                    "core:sample_count": int(len(iq)),
                    "core:label": str(metadata.get("signal_class", -1)),
                    "lpi:metadata": {k: v for k, v in metadata.items()
                                     if isinstance(v, (int, float, str, bool))},
                }
            ],
        }


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import tempfile, os

    rng = np.random.default_rng(42)
    N = 1024
    iq = (rng.standard_normal(N) + 1j * rng.standard_normal(N)).astype(np.complex64)
    meta = {
        "signal_class": 1, "hop_rate": 500.0, "snr_db": 10.0,
        "carrier_freq": 1e6, "fs": 10e6, "duration": 0.01,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        base = os.path.join(tmpdir, "test_signal")
        writer = SigMFWriter()
        dp, mp = writer.write(iq, meta, base)
        assert dp.exists() and mp.exists()

        iq_loaded, meta_loaded = SigMFWriter.load(base)
        assert iq_loaded.shape == iq.shape, "Shape mismatch"
        assert np.allclose(iq_loaded.real, iq.real, atol=1e-5), "Real mismatch"
        assert np.allclose(iq_loaded.imag, iq.imag, atol=1e-5), "Imag mismatch"
        log.info("SigMF round-trip OK: %d samples", len(iq_loaded))

    print("sigmf_writer.py self-test: OK")
