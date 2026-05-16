"""Tests for evaluation metrics."""
import numpy as np, pytest
from src.evaluation.metrics import classification_metrics, hop_rate_metrics, full_report

RNG = np.random.default_rng(99)

def test_perfect_classification():
    y = RNG.integers(0, 5, 200)
    m = classification_metrics(y, y)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0

def test_classification_metrics_keys():
    y = RNG.integers(0, 5, 100)
    p = RNG.integers(0, 5, 100)
    m = classification_metrics(y, p)
    for k in ["accuracy", "macro_f1", "weighted_f1", "per_class_f1", "confusion_matrix"]:
        assert k in m

def test_random_classifier_accuracy():
    y = np.zeros(500, dtype=int)
    p = RNG.integers(0, 5, 500)
    m = classification_metrics(y, p)
    assert 0.0 <= m["accuracy"] <= 1.0

def test_hop_rate_metrics_perfect():
    hr = np.array([100.0, 500.0, 1000.0, 5000.0])
    m = hop_rate_metrics(hr, hr)
    assert m["mae"] == pytest.approx(0.0, abs=1e-5)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-5)

def test_hop_rate_metrics_with_error():
    hr = np.array([500.0] * 100)
    pred = hr * 1.05   # 5% error
    m = hop_rate_metrics(hr, pred)
    assert m["mape"] == pytest.approx(5.0, abs=1.0)
    assert m["within_10pct"] == 1.0

def test_hop_rate_fh_mask():
    hr_true = np.ones(100) * 500.0
    hr_pred = hr_true + 10.0
    labels = np.zeros(100, dtype=int)
    labels[:50] = 1   # FH_Slow
    mask = labels == 1
    m = hop_rate_metrics(hr_true, hr_pred, fh_mask=mask)
    # Only 50 FH samples used; MAE should be ~10
    assert m["mae"] == pytest.approx(10.0, abs=1.0)

def test_full_report_structure():
    y = RNG.integers(0, 5, 200)
    p = RNG.integers(0, 5, 200)
    hr = RNG.uniform(10, 5000, 200)
    r = full_report(y, p, hr, hr * 1.1)
    assert "classification" in r and "hop_rate" in r
    assert "accuracy" in r["classification"]
    assert "mae" in r["hop_rate"]
