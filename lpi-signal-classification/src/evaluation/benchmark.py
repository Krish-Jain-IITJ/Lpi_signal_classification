# src/evaluation/benchmark.py
"""Full benchmark: runs all models on test set and produces comparison table."""
from __future__ import annotations
import time
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.evaluation.metrics import classification_metrics, hop_rate_metrics, format_report
from src.utils.logger import get_logger
log = get_logger(__name__)

CLASS_NAMES = ["Burst", "FH_Slow", "FH_Fast", "Hybrid", "Noise"]

def benchmark_model(model: nn.Module, loader: DataLoader, model_name: str = "model",
                    device: Optional[str] = None) -> Dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    all_preds, all_labels, all_probs, all_hr_true, all_hr_pred, all_snr = [], [], [], [], [], []
    total_time = 0.0; n_samples = 0

    with torch.no_grad():
        for batch in loader:
            iq = batch["iq"].to(device)
            spec = batch.get("spectrogram")
            if spec is not None: spec = spec.to(device)
            t0 = time.perf_counter()
            try: out = model(iq, spec)
            except TypeError: out = model(iq)
            total_time += time.perf_counter() - t0

            if isinstance(out, (tuple, list)):
                logits, hop_pred = out[0], out[1].squeeze(-1).cpu().numpy()
            else:
                logits = out; hop_pred = np.zeros(iq.size(0))

            probs = torch.softmax(logits, -1).cpu().numpy()
            all_preds.extend(probs.argmax(-1).tolist())
            all_labels.extend(batch["label"].numpy().tolist())
            all_probs.append(probs)
            all_hr_true.extend(batch["hop_rate"].numpy().tolist())
            all_hr_pred.extend(hop_pred.tolist())
            all_snr.extend(batch["snr_db"].numpy().tolist())
            n_samples += iq.size(0)

    y_true = np.array(all_labels); y_pred = np.array(all_preds)
    hr_true = np.array(all_hr_true); hr_pred = np.array(all_hr_pred)
    y_proba = np.concatenate(all_probs, axis=0)
    fh_mask = (y_true == 1) | (y_true == 2)

    cls_m = classification_metrics(y_true, y_pred, y_proba)
    hr_m = hop_rate_metrics(hr_true, hr_pred, fh_mask)
    throughput = n_samples / total_time if total_time > 0 else 0.0

    result = {"model": model_name, "n_samples": n_samples,
              "throughput_samples_per_sec": round(throughput, 1),
              "inference_ms_per_sample": round(total_time / n_samples * 1000, 3),
              **cls_m, "hop_rate": hr_m}
    log.info("[%s] acc=%.4f f1=%.4f throughput=%.0f s/sec",
             model_name, cls_m["accuracy"], cls_m["macro_f1"], throughput)
    return result

def compare_models(models: Dict[str, nn.Module], loader: DataLoader, device: Optional[str] = None) -> List[Dict]:
    results = []
    for name, model in models.items():
        r = benchmark_model(model, loader, name, device)
        results.append(r)
    print_comparison_table(results)
    return results

def print_comparison_table(results: List[Dict]) -> None:
    hdr = f"{'Model':<22} {'Acc':>6} {'F1':>6} {'AUC':>6} {'HR-MAE':>8} {'ms/smp':>8}"
    print("=" * 60); print(hdr); print("-" * 60)
    for r in results:
        auc = r.get("roc_auc_ovr", float("nan"))
        hr_mae = r.get("hop_rate", {}).get("mae", float("nan"))
        ms = r.get("inference_ms_per_sample", float("nan"))
        print(f"{r['model']:<22} {r['accuracy']:>6.4f} {r['macro_f1']:>6.4f} "
              f"{auc:>6.4f} {hr_mae:>8.1f} {ms:>8.3f}")
    print("=" * 60)

if __name__ == "__main__":
    B, N = 8, 256
    class Dummy(nn.Module):
        def __init__(self, s=0):
            super().__init__(); torch.manual_seed(s); self.fc = nn.Linear(2*N, 5)
        def forward(self, x, spec=None): return self.fc(x.flatten(1))
    class FakeLoader:
        def __iter__(self):
            for _ in range(5):
                yield {"iq": torch.randn(B,2,N), "label": torch.randint(0,5,(B,)),
                       "hop_rate": torch.rand(B)*5000, "snr_db": torch.randn(B)*10}
    models = {"CNN": Dummy(0), "ResNet": Dummy(1)}
    compare_models(models, FakeLoader(), device="cpu")
    print("benchmark.py self-test: OK")
