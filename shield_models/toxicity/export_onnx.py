"""
export_onnx.py
==============
Export a fine-tuned toxicity checkpoint to ONNX (FP32), quantize it to INT8, and verify
that quantization keeps accuracy (target: < 1.0 point macro-F1 drop).

Outputs (``--output-dir``, default ``shield_models/exported/phase2``):
  toxicity_model.onnx         FP32, dynamic batch and sequence axes (Git LFS)
  toxicity_model_int8.onnx    dynamic INT8 weights via onnxruntime.quantization (Git LFS)
  toxicity_tokenizer/         tokenizer files, so inference never needs the network
  toxicity_config.json        runtime config (calibration fields are filled by calibrate_thresholds.py)
  toxicity_export_report.json sizes, PyTorch vs FP32 vs INT8 metrics, F1 drop

It also writes the INT8 model's val/test logits into the run directory; calibration and
evaluation use those so the numbers describe the model that is actually deployed.

Usage:
    python -m shield_models.toxicity.export_onnx --run-dir shield_models/runs/distilbert
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from shield_models.toxicity.phase2_inference import ToxicityInference
from shield_models.toxicity.metrics import classification_report, toxic_probability
from shield_models.toxicity.train_toxicity_v2 import load_split, noisy_copy

logger = logging.getLogger(__name__)

EXPORT_DIR = Path("shield_models/exported/phase2")
MAX_INT8_F1_DROP = 0.01


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_fp32(checkpoint: Path, onnx_path: Path, opset: int) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval()
    model.config.return_dict = True
    dummy = torch.ones((1, 16), dtype=torch.long)
    torch.onnx.export(
        _LogitsOnly(model), (dummy, torch.ones_like(dummy)), str(onnx_path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                      "attention_mask": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch"}},
        opset_version=opset, do_constant_folding=True, dynamo=False,
    )


def quantize_int8(fp32_path: Path, int8_path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)


def size_mb(path: Path) -> float:
    return round(path.stat().st_size / 1e6, 2)


def evaluate_backends(run_dir: Path, output_dir: Path, config: Dict) -> Dict:
    """Score val/test (clean and ASR-noised) with FP32 and INT8; keep INT8 logits for calibration."""
    tokenizer_dir = output_dir / "toxicity_tokenizer"
    engines = {
        name: ToxicityInference(model_path=output_dir / file, tokenizer_path=tokenizer_dir,
                                config_path=output_dir / "toxicity_config.json")
        for name, file in (("onnx_fp32", "toxicity_model.onnx"), ("onnx_int8", "toxicity_model_int8.onnx"))
    }
    seed = int(config.get("seed", 13))
    report: Dict[str, Dict] = {}
    for split in ("val", "test"):
        df = load_split(Path(config["data_dir"]), split, config.get("val_limit") if split == "val" else None, seed)
        variants = {"clean": df["text"].tolist(), "asr_noisy": noisy_copy(df["text"].tolist(), seed + 1)}
        for variant, texts in variants.items():
            for name, engine in engines.items():
                logits = np.concatenate([engine.logits(texts[i:i + 64]) for i in range(0, len(texts), 64)])
                report.setdefault(name, {})[f"{split}_{variant}"] = classification_report(
                    df["label"], toxic_probability(logits))
                if name == "onnx_int8":
                    np.save(run_dir / f"onnx_int8_{split}_{variant}_logits.npy", logits)
    return report


def export(run_dir: Path, output_dir: Path = EXPORT_DIR, opset: int = 17) -> Dict:
    checkpoint = run_dir / "best"
    results = json.loads((run_dir / "results.json").read_text())
    train_config = results["config"]
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path, int8_path = output_dir / "toxicity_model.onnx", output_dir / "toxicity_model_int8.onnx"

    export_fp32(checkpoint, fp32_path, opset)
    quantize_int8(fp32_path, int8_path)
    AutoTokenizer.from_pretrained(checkpoint).save_pretrained(output_dir / "toxicity_tokenizer")

    config_path = output_dir / "toxicity_config.json"
    runtime_config = json.loads(config_path.read_text()) if config_path.exists() else {}
    runtime_config.update({
        "base_model": results["model"],
        "max_length": train_config["max_length"],
        "labels": {"0": "non_toxic", "1": "toxic"},
        "calibration": {"method": "temperature", "temperature": 1.0},  # reset; calibrate_thresholds.py refits
        "censor_threshold": runtime_config.get("censor_threshold", 0.60),
        "source_run": str(run_dir),
    })
    config_path.write_text(json.dumps(runtime_config, indent=2))

    backends = evaluate_backends(run_dir, output_dir, train_config)
    backends["pytorch"] = {f"test_{k}": v for k, v in results["test_metrics"].items()}
    drops = {
        variant: backends["onnx_fp32"][f"test_{variant}"]["f1_macro"] - backends["onnx_int8"][f"test_{variant}"]["f1_macro"]
        for variant in ("clean", "asr_noisy")
    }
    report = {
        "base_model": results["model"],
        "opset": opset,
        "size_mb": {"fp32": size_mb(fp32_path), "int8": size_mb(int8_path)},
        "int8_f1_macro_drop": drops,
        "int8_within_target": all(d < MAX_INT8_F1_DROP for d in drops.values()),
        "metrics_at_0_5": backends,
    }
    (output_dir / "toxicity_export_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and INT8-quantize the toxicity model.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=EXPORT_DIR)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    report = export(args.run_dir, args.output_dir, args.opset)
    print(json.dumps({k: report[k] for k in ("size_mb", "int8_f1_macro_drop", "int8_within_target")}, indent=2))


if __name__ == "__main__":
    main()
