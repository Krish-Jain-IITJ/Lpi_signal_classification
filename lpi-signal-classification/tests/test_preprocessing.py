"""Tests for preprocessing pipeline."""
import numpy as np, pytest
from src.preprocessing.normalization import normalize_iq, normalize_power, normalize_spectrogram, RunningNormalizer
from src.preprocessing.time_frequency.stft import STFTTransform

@pytest.fixture
def iq():
    rng = np.random.default_rng(1)
    return (5*rng.standard_normal(10000) + 1j*3*rng.standard_normal(10000)).astype(np.complex64)

def test_normalize_iq_zero_mean(iq):
    n = normalize_iq(iq)
    assert abs(n.real.mean()) < 0.05
    assert abs(n.imag.mean()) < 0.05

def test_normalize_iq_unit_var(iq):
    n = normalize_iq(iq)
    assert abs(n.real.std() - 1.0) < 0.05
    assert abs(n.imag.std() - 1.0) < 0.05

def test_normalize_power(iq):
    n = normalize_power(iq)
    assert abs(np.mean(np.abs(n)**2) - 1.0) < 0.05

def test_normalize_spectrogram_minmax():
    spec = np.random.default_rng(0).uniform(-5, 5, (128, 64)).astype(np.float32)
    ns = normalize_spectrogram(spec, "minmax")
    assert ns.min() >= 0.0 and ns.max() <= 1.0 + 1e-6

def test_normalize_spectrogram_zscore():
    spec = np.random.default_rng(0).uniform(-5, 5, (128, 64)).astype(np.float32)
    ns = normalize_spectrogram(spec, "zscore")
    assert abs(ns.mean()) < 0.1 and abs(ns.std() - 1.0) < 0.1

def test_running_normalizer(iq):
    rn = RunningNormalizer(ema_alpha=0.1)
    rn.update(iq)
    out = rn.normalize(iq[:100])
    assert out.shape == (100,)
    mean, var, n = rn.stats
    assert n == len(iq)

def test_stft_shape():
    rng = np.random.default_rng(2)
    iq = (rng.standard_normal(10000) + 1j*rng.standard_normal(10000)).astype(np.complex64)
    stft = STFTTransform(n_fft=64, hop_length=16)
    spec = stft.compute(iq)
    assert spec.ndim == 2
    assert spec.shape[0] == 33   # n_fft//2 + 1

def test_stft_range():
    rng = np.random.default_rng(3)
    iq = (rng.standard_normal(10000) + 1j*rng.standard_normal(10000)).astype(np.complex64)
    spec = STFTTransform(n_fft=64, hop_length=16).compute(iq)
    assert spec.min() >= 0.0 and spec.max() <= 1.0 + 1e-5

def test_stft_batch():
    rng = np.random.default_rng(4)
    iqs = (rng.standard_normal((4, 10000)) + 1j*rng.standard_normal((4, 10000))).astype(np.complex64)
    specs = STFTTransform(n_fft=64, hop_length=16).compute_batch(iqs)
    assert specs.shape[0] == 4
