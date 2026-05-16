"""Tests for deep learning models."""
import pytest, torch
from src.models.deep_learning.cnn2d import CNN2DBackbone
from src.models.deep_learning.resnet1d import ResNet1DBackbone
from src.models.deep_learning.lstm_classifier import LSTMClassifier
from src.models.deep_learning.conformer import ConformerLPI, IQConformerBranch
from src.models.hop_rate_estimation.regression_head import HopRateRegressionHead

B, N = 4, 512

def test_cnn1d_model():
    from src.models.deep_learning.cnn1d import CNN1DModel
    m = CNN1DModel(in_channels=2, filters=(32, 64), kernel_sizes=(7, 5), pool_size=2,
                   fc_hidden=64, n_classes=5)
    x = torch.randn(B, 2, N)
    out = m(x)
    assert out.shape == (B, 5)

def test_cnn2d_backbone():
    m = CNN2DBackbone(in_channels=1, filters=(16, 32))
    x = torch.randn(B, 1, 64, 32)
    out = m(x)
    assert out.shape == (B, 32)

def test_resnet1d_backbone():
    from src.models.deep_learning.resnet1d import ResNet1DBackbone
    m = ResNet1DBackbone(in_channels=2, base_filters=32, n_blocks=[1, 1, 1, 1])
    x = torch.randn(B, 2, N)
    out = m(x)
    assert out.shape[0] == B

def test_lstm_classifier():
    m = LSTMClassifier(patch_size=32, hidden_size=64, num_layers=2, n_classes=5)
    x = torch.randn(B, 2, N)
    out = m(x)
    assert out.shape == (B, 5)

def test_conformer_forward():
    m = ConformerLPI(d_model=32, n_conformer_blocks=1, nhead=2,
                     spec_base_filters=8, spec_n_layers=2, fusion_hidden=32)
    iq = torch.randn(B, 2, N)
    spec = torch.randn(B, 1, 33, 32)
    logits, hop = m(iq, spec)
    assert logits.shape == (B, 5)
    assert hop.shape == (B, 1)

def test_conformer_no_spec():
    m = ConformerLPI(d_model=32, n_conformer_blocks=1, nhead=2,
                     spec_base_filters=8, spec_n_layers=2, fusion_hidden=32)
    iq = torch.randn(B, 2, N)
    logits, hop = m(iq, None)
    assert logits.shape == (B, 5)

def test_regression_head():
    h = HopRateRegressionHead(in_features=64)
    feat = torch.randn(B, 64)
    pred = h(feat)
    assert pred.shape == (B, 1)
    assert (pred >= 0).all()

def test_gradient_flow_conformer():
    m = ConformerLPI(d_model=32, n_conformer_blocks=1, nhead=2,
                     spec_base_filters=8, spec_n_layers=2, fusion_hidden=32)
    iq = torch.randn(B, 2, N)
    logits, _ = m(iq)
    loss = logits.sum()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients computed"
