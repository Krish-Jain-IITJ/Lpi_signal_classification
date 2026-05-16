"""Tests for signal generation modules."""
import numpy as np, pytest
from src.signal_generation.fh_generator import FHGenerator
from src.signal_generation.burst_generator import BurstGenerator
from src.signal_generation.channel_model import ChannelModel
from src.signal_generation.lpi_waveforms import generate_fhss, generate_dsss, generate_lfm, generate_hybrid

RNG = np.random.default_rng(42)

@pytest.fixture
def fh_gen(): return FHGenerator(fs=1e6, freq_min=0.1e6, freq_max=0.4e6, n_frequencies=16, duration=0.01, rng=np.random.default_rng(0))

@pytest.fixture
def burst_gen(): return BurstGenerator(fs=1e6, burst_duration=1e-4, burst_interval=5e-4, total_duration=0.01, rng=np.random.default_rng(0))

@pytest.fixture
def channel(): return ChannelModel(rng=np.random.default_rng(0))

def test_fh_slow_shape(fh_gen):
    iq, meta = fh_gen.generate_slow_fh(hop_rate=200.0)
    assert iq.dtype == np.complex64
    assert iq.shape == (10000,)
    assert meta["signal_class"] == 1

def test_fh_fast_shape(fh_gen):
    iq, meta = fh_gen.generate_fast_fh(hop_rate=5000.0)
    assert iq.shape == (10000,)
    assert meta["signal_class"] == 2

def test_fh_batch(fh_gen):
    batch, metas = fh_gen.generate_batch(4, mode="mixed")
    assert batch.shape == (4, 10000)
    assert len(metas) == 4

def test_burst_shape(burst_gen):
    for mod in ["OOK", "BPSK", "FSK", "LFM"]:
        iq, meta = burst_gen.generate(modulation=mod)
        assert iq.dtype == np.complex64, f"{mod}: dtype"
        assert len(iq) == 10000, f"{mod}: length"

def test_awgn_snr(channel):
    N = 50000
    sig = np.exp(1j * np.linspace(0, 2*np.pi, N)).astype(np.complex64)
    for snr_db in [-10.0, 0.0, 10.0, 20.0]:
        noisy, _ = channel.add_awgn(sig, snr_db)
        sig_p = np.mean(np.abs(sig)**2)
        noise_p = np.mean(np.abs(noisy - sig)**2)
        measured = 10 * np.log10(sig_p / (noise_p + 1e-15))
        assert abs(measured - snr_db) < 1.0, f"SNR {snr_db} dB: got {measured:.2f}"

def test_awgn_batch(channel):
    sig = np.ones((4, 10000), dtype=np.complex64)
    noisy, _ = channel.add_awgn(sig, snr_db=10.0)
    assert noisy.shape == (4, 10000)

def test_rayleigh_fading(channel):
    sig = np.ones(10000, dtype=np.complex64)
    faded = channel.add_rayleigh_fading(sig)
    assert faded.shape == sig.shape

def test_generate_fhss():
    iq, meta = generate_fhss(fs=1e6, duration=0.01, hop_rate=200.0)
    assert iq.shape == (10000,) and iq.dtype == np.complex64

def test_generate_dsss():
    iq, meta = generate_dsss(fs=1e6, duration=0.01, chip_rate=0.4e6)
    assert iq.shape == (10000,)

def test_generate_lfm():
    iq, meta = generate_lfm(fs=1e6, duration=0.01, bandwidth=0.3e6)
    assert iq.shape == (10000,)

def test_generate_hybrid():
    iq, meta = generate_hybrid(fs=1e6, duration=0.01)
    assert iq.shape == (10000,) and meta["signal_class"] == 3
