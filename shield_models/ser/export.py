"""
export.py
=========
Export SER v2 to the single-file ONNX contract used by
``shield_models/inference/ser_inference.py``:

- ``ser_w2v_full.onnx``       input ``audio`` (1, samples) float32 → output ``logits`` (1, 7), opset 17
- ``ser_w2v_full_int8.onnx``  dynamic int8: MatMul/Gemm weights quantised, convolutions left fp32
                              (the shipped file has 22 MatMulInteger and 8 fp32 Conv nodes)
- ``ser_w2v_meta.json``       labels, temperatures, anger_threshold, input/output contract
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from shield_models.ser.model import BACKBONE, FEATURE_DIM, LABELS, LAYER, SERFullModel

OPSET = 17
INPUT_NAME = "audio"
OUTPUT_NAME = "logits"


def export_onnx(model: SERFullModel, path: Path, sample_seconds: float = 1.0) -> Path:
    """Trace ``model`` to ONNX with a dynamic ``samples`` axis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, int(16_000 * sample_seconds)) * 0.1
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), str(path),
            input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {1: "samples"}},
            opset_version=OPSET, do_constant_folding=True, dynamo=False,
        )
    return path


def quantize_int8(src: Path, dst: Path) -> Path:
    """Dynamic int8 quantisation of MatMul/Gemm weights (QInt8), as in the shipped file."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), op_types_to_quantize=["MatMul", "Gemm"],
                     weight_type=QuantType.QInt8)
    return Path(dst)


def onnx_logits(path: Path, audio: np.ndarray) -> np.ndarray:
    """Run an exported file on one waveform; returns ``(7,)`` logits."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {INPUT_NAME: np.asarray(audio, np.float32).reshape(1, -1)})[0][0]


def check_export(model: SERFullModel, path: Path, audio: np.ndarray, atol: float = 1e-3) -> float:
    """Max |torch - onnx| logit difference on ``audio``; raises if above ``atol``."""
    with torch.no_grad():
        ref = model(torch.from_numpy(np.asarray(audio, np.float32)).reshape(1, -1))[0].numpy()
    diff = float(np.max(np.abs(ref - onnx_logits(path, audio))))
    if diff > atol:
        raise RuntimeError(f"ONNX export of {path.name} differs from torch by {diff:.2e} > {atol}")
    return diff


def build_meta(temperature: Dict[str, float], anger_threshold: float,
               anger_threshold_condition: str = "degraded",
               onnx_file: str = "ser_w2v_full.onnx", onnx_int8: str = "ser_w2v_full_int8.onnx",
               final_model: str = "aug", extra: Optional[Dict[str, Any]] = None,
               labels: Sequence[str] = LABELS) -> Dict[str, Any]:
    """Metadata in the schema of the shipped ``ser_w2v_meta.json`` (``labels``: the head's outputs)."""
    meta: Dict[str, Any] = {
        "labels": list(labels),
        "temperature": {k: float(v) for k, v in temperature.items()},
        "anger_threshold": float(anger_threshold),
        "anger_threshold_condition": anger_threshold_condition,
        "backbone": BACKBONE,
        "layer": LAYER,
        "pooling": "mean+std",
        "embedding_dim": FEATURE_DIM,
        "final_model": final_model,
        "onnx_file": onnx_file,
        "onnx_int8": onnx_int8,
        "normalisation_inside_onnx": True,
        "input": {"name": INPUT_NAME, "shape": [1, "samples"], "sample_rate": 16000, "dtype": "float32"},
        "output": {"name": OUTPUT_NAME, "shape": [1, len(labels)]},
    }
    if extra:
        meta.update(extra)
    return meta


def write_json(data: Dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def head_from_onnx(path: Path) -> "tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]":
    """Read ``mu``, ``sd`` and the ``head.*`` state dict out of a full SER ONNX file.

    Used to check that :class:`SERFullModel` + the public wav2vec2-base
    checkpoint reproduces a shipped graph (``verify_against``).
    """
    import onnx
    from onnx import numpy_helper

    inits = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(path)).graph.initializer}
    head = {k[len("head."):]: torch.from_numpy(v.copy()) for k, v in inits.items() if k.startswith("head.")}
    if not head or "mu" not in inits or "sd" not in inits:
        raise ValueError(f"{path} has no head.*/mu/sd initializers; not a full SER v2 graph.")
    head["net.1.num_batches_tracked"] = torch.tensor(0)
    head["net.5.num_batches_tracked"] = torch.tensor(0)
    return torch.from_numpy(inits["mu"].copy()), torch.from_numpy(inits["sd"].copy()), head


def verify_against(shipped: Path, backbone: torch.nn.Module, audio: np.ndarray) -> float:
    """Max |logit| difference between the shipped graph and the rebuilt torch model."""
    from shield_models.ser.model import SERHead

    mu, sd, state = head_from_onnx(shipped)
    head = SERHead(in_dim=mu.numel())
    head.load_state_dict(state)
    model = SERFullModel(backbone, head.eval(), mu, sd).eval()
    with torch.no_grad():
        ref = model(torch.from_numpy(np.asarray(audio, np.float32)).reshape(1, -1))[0].numpy()
    return float(np.max(np.abs(ref - onnx_logits(shipped, audio))))
