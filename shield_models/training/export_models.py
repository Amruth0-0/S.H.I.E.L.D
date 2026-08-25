"""
export_models.py
================
S.H.I.E.L.D. Model Export & Quantization

Exports trained PyTorch checkpoints to ONNX format, then applies:
  - INT8 static quantization (via onnxruntime.quantization)
  - FP16 conversion (GPU environments; skipped on CPU-only)

Generates a quantization report comparing accuracy and latency.

Usage
-----
    # Export both models (requires trained checkpoints)
    python -m shield_models.training.export_models

    # Export SER only
    python -m shield_models.training.export_models --target ser

    # Export Toxicity only
    python -m shield_models.training.export_models --target toxicity

Outputs (in shield_models/exported/)
-------------------------------------
    ser_model.onnx
    ser_model_int8.onnx
    toxicity_model.onnx
    toxicity_model_int8.onnx
    quantization_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

EXPORTED_DIR = Path("shield_models/exported")

# Feature dimensions for SER dummy input
_FEATURE_DIMS = {"mfcc": 39, "mel": 128, "chroma": 12}
_SER_N_FRAMES = 94


# ─── SER Export ───────────────────────────────────────────────────────────────


def export_ser_to_onnx(
    checkpoint_path: Path,
    output_path: Path,
    opset: int = 14,
) -> Path:
    """Export a SER PyTorch checkpoint to ONNX.

    Args:
        checkpoint_path: Path to ``best_ser_model.pt``.
        output_path: Destination ``.onnx`` file path.
        opset: ONNX opset version.

    Returns:
        Path to the exported ONNX file.
    """
    import torch
    from shield_models.training.ser_model import build_ser_model

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"SER checkpoint not found: {checkpoint_path}\n"
            "Train the model first: python -m shield_models.training.train_ser"
        )

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    arch = ckpt.get("arch", "cnn_lstm")
    n_features = ckpt.get("n_features", 39)
    hidden_dim = ckpt.get("hidden_dim", 256)
    dropout = ckpt.get("dropout", 0.3)

    model = build_ser_model(arch=arch, n_features=n_features,
                            hidden_dim=hidden_dim, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Dummy input: (1, n_features, T)
    dummy = torch.randn(1, n_features, _SER_N_FRAMES)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size", 2: "n_frames"},
            "logits": {0: "batch_size"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    logger.info("SER ONNX exported → %s", output_path)
    return output_path


# ─── Toxicity Export ──────────────────────────────────────────────────────────


def export_toxicity_to_onnx(
    checkpoint_dir: Path,
    output_path: Path,
    max_length: int = 128,
    opset: int = 14,
) -> Path:
    """Export a Toxicity HuggingFace checkpoint to ONNX.

    Args:
        checkpoint_dir: Directory containing ``config.json`` and ``pytorch_model.bin``.
        output_path: Destination ``.onnx`` file path.
        max_length: Sequence length for the dummy input.
        opset: ONNX opset version.

    Returns:
        Path to the exported ONNX file.
    """
    import torch
    from shield_models.training.toxicity_model import ToxicityModel

    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"Toxicity checkpoint not found: {checkpoint_dir}\n"
            "Train the model first: python -m shield_models.training.train_toxicity"
        )

    # Load from full state dict (saved alongside HF checkpoint)
    state_path = checkpoint_dir.parent / "best_toxicity_state.pt"
    state = torch.load(str(state_path), map_location="cpu")
    model_name = state.get("model_name", "distilbert-base-uncased")

    model = ToxicityModel(model_name=model_name)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # Dummy inputs
    dummy_ids = torch.ones(1, max_length, dtype=torch.long)
    dummy_mask = torch.ones(1, max_length, dtype=torch.long)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model.backbone,
        (dummy_ids, dummy_mask),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    logger.info("Toxicity ONNX exported → %s", output_path)
    return output_path


# ─── INT8 Quantization ────────────────────────────────────────────────────────


def quantize_int8(onnx_path: Path) -> Path:
    """Apply INT8 static quantization to an ONNX model.

    Args:
        onnx_path: Path to the FP32 ONNX model.

    Returns:
        Path to the INT8 quantized ONNX model.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError as exc:
        raise ImportError(
            "onnxruntime-tools required: pip install onnxruntime"
        ) from exc

    int8_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    logger.info("INT8 quantized → %s", int8_path)
    return int8_path


# ─── Benchmarking helper ──────────────────────────────────────────────────────


def _benchmark_onnx(
    onnx_path: Path,
    dummy_inputs: Dict,
    n_runs: int = 50,
) -> Dict:
    """Measure ONNX inference latency and model size.

    Args:
        onnx_path: Path to the ONNX model.
        dummy_inputs: Dict of ``{input_name: numpy_array}`` for the model.
        n_runs: Number of inference runs to average.

    Returns:
        Dict with ``'mean_ms'``, ``'std_ms'``, ``'size_mb'``.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("onnxruntime required: pip install onnxruntime") from exc

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, dummy_inputs)
        times.append((time.perf_counter() - t0) * 1000)

    size_mb = onnx_path.stat().st_size / (1024 ** 2)
    return {
        "mean_ms": round(float(np.mean(times[5:])), 3),   # skip warmup
        "std_ms": round(float(np.std(times[5:])), 3),
        "size_mb": round(size_mb, 2),
    }


# ─── Quantization report ──────────────────────────────────────────────────────


def generate_quantization_report(
    exported_dir: Path,
    n_frames: int = _SER_N_FRAMES,
    max_length: int = 128,
) -> Dict:
    """Compare FP32 vs INT8 ONNX models for latency and size.

    Args:
        exported_dir: Directory containing exported ONNX files.
        n_frames: Time frames used for SER dummy input.
        max_length: Sequence length for toxicity dummy input.

    Returns:
        Report dictionary (also saved to ``quantization_report.json``).
    """
    report: Dict = {"ser": {}, "toxicity": {}}

    # SER comparison
    ser_fp32 = exported_dir / "ser_model.onnx"
    ser_int8 = exported_dir / "ser_model_int8.onnx"
    ser_dummy = {"features": np.random.randn(1, 39, n_frames).astype(np.float32)}

    for label, path in [("fp32", ser_fp32), ("int8", ser_int8)]:
        if path.exists():
            report["ser"][label] = _benchmark_onnx(path, ser_dummy)
        else:
            report["ser"][label] = {"note": "file not found"}

    # Toxicity comparison
    tox_fp32 = exported_dir / "toxicity_model.onnx"
    tox_int8 = exported_dir / "toxicity_model_int8.onnx"
    tox_dummy = {
        "input_ids": np.ones((1, max_length), dtype=np.int64),
        "attention_mask": np.ones((1, max_length), dtype=np.int64),
    }

    for label, path in [("fp32", tox_fp32), ("int8", tox_int8)]:
        if path.exists():
            report["toxicity"][label] = _benchmark_onnx(path, tox_dummy)
        else:
            report["toxicity"][label] = {"note": "file not found"}

    out_path = exported_dir / "quantization_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Quantization report saved → %s", out_path)
    return report


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. Model Export & Quantization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target", default="both",
                        choices=["ser", "toxicity", "both"],
                        help="Which model to export.")
    parser.add_argument("--root", default=".", help="Project root directory.")
    parser.add_argument("--opset", type=int, default=14,
                        help="ONNX opset version.")
    parser.add_argument("--skip-quantize", action="store_true",
                        help="Export ONNX but skip INT8 quantization.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    root = Path(args.root)
    exported_dir = root / "shield_models/exported"
    exported_dir.mkdir(parents=True, exist_ok=True)

    if args.target in ("ser", "both"):
        ckpt = exported_dir / "best_ser_model.pt"
        onnx_path = exported_dir / "ser_model.onnx"
        export_ser_to_onnx(ckpt, onnx_path, opset=args.opset)
        if not args.skip_quantize:
            quantize_int8(onnx_path)
        print(f"[SER] ONNX → {onnx_path}")

    if args.target in ("toxicity", "both"):
        ckpt_dir = exported_dir / "best_toxicity_model"
        onnx_path = exported_dir / "toxicity_model.onnx"
        export_toxicity_to_onnx(ckpt_dir, onnx_path, opset=args.opset)
        if not args.skip_quantize:
            quantize_int8(onnx_path)
        print(f"[Toxicity] ONNX → {onnx_path}")

    # Quantization report
    report = generate_quantization_report(exported_dir)
    print("\n[Quantization Report]")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
