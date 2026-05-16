#!/usr/bin/env python
# scripts/export_onnx.py
"""Export a trained PyTorch model to ONNX for edge deployment."""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
from pathlib import Path
from src.utils.logger import get_logger
log = get_logger(__name__)

def export(checkpoint: str, model_name: str, out_path: str,
           iq_length: int = 100000, batch_size: int = 1,
           opset: int = 17, device: str = "cpu"):
    from src.utils.config_parser import load_config
    from src.training.trainer import build_model
    train_cfg = load_config("config/train_config.yaml")
    model_cfg  = load_config("config/model_config.yaml")

    model = build_model(model_name, model_cfg, train_cfg)
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()

    dummy_iq   = torch.zeros(batch_size, 2, iq_length)
    dummy_spec = torch.zeros(batch_size, 1, 129, 1563)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # Try dual-input export first, fall back to IQ-only
    try:
        torch.onnx.export(
            model, (dummy_iq, dummy_spec), out_path,
            input_names=["iq", "spectrogram"],
            output_names=["logits", "hop_rate"],
            dynamic_axes={"iq": {0: "batch"}, "spectrogram": {0: "batch"},
                          "logits": {0: "batch"}, "hop_rate": {0: "batch"}},
            opset_version=opset, do_constant_folding=True,
        )
    except TypeError:
        torch.onnx.export(
            model, dummy_iq, out_path,
            input_names=["iq"], output_names=["logits"],
            dynamic_axes={"iq": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset, do_constant_folding=True,
        )

    size_mb = Path(out_path).stat().st_size / 1e6
    log.info("Exported ONNX model: %s  (%.1f MB)", out_path, size_mb)

    # Verify with onnxruntime if available
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        feed = {sess.get_inputs()[0].name: dummy_iq.numpy()}
        _ = sess.run(None, feed)
        log.info("ONNX Runtime verification: PASS")
    except ImportError:
        log.warning("onnxruntime not installed — skipping verification.")
    except Exception as e:
        log.error("ONNX Runtime verification FAILED: %s", e)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="conformer")
    parser.add_argument("--out",   default="exports/model.onnx")
    parser.add_argument("--iq_length", type=int, default=100000)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export(args.checkpoint, args.model, args.out, args.iq_length, opset=args.opset)

if __name__ == "__main__":
    main()
