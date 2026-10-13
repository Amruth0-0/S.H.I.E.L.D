"""
compare_models.py
=================
Compare fine-tuned toxicity candidates (DistilBERT, HateBERT, RoBERTa) on accuracy vs CPU speed.

For every run directory it reads ``results.json`` (validation and test metrics from
``train_toxicity_v2``), exports an INT8 ONNX copy into ``<run>/onnx/`` and benchmarks single
snippet latency. The recommended model is the one with the best *validation* score among
those meeting the P95 < 80 ms target; test numbers are reported but never used to choose.

Writes ``shield_models/exported/phase2/toxicity_model_comparison.json``.

Usage:
    python -m shield_models.toxicity.compare_models --runs shield_models/runs/distilbert \
        shield_models/runs/hatebert shield_models/runs/roberta
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

from shield_models.toxicity.phase2_benchmark import TARGET_P95_MS, TRANSCRIPT_SNIPPETS, measure_latency
from shield_models.toxicity.phase2_inference import ToxicityInference
from shield_models.toxicity.export_onnx import export_fp32, quantize_int8, size_mb

OUTPUT_PATH = Path("shield_models/exported/phase2/toxicity_model_comparison.json")


def profile_run(run_dir: Path, latency_runs: int, threads: int) -> Dict:
    results = json.loads((run_dir / "results.json").read_text())
    onnx_dir = run_dir / "onnx"
    onnx_dir.mkdir(exist_ok=True)
    fp32, int8 = onnx_dir / "model.onnx", onnx_dir / "model_int8.onnx"
    export_fp32(run_dir / "best", fp32, opset=17)
    quantize_int8(fp32, int8)
    AutoTokenizer.from_pretrained(run_dir / "best").save_pretrained(onnx_dir / "tokenizer")
    (onnx_dir / "config.json").write_text(json.dumps({"max_length": results["config"]["max_length"]}))
    latency = {}
    for name, path in (("fp32", fp32), ("int8", int8)):
        engine = ToxicityInference(model_path=path, tokenizer_path=onnx_dir / "tokenizer",
                                   config_path=onnx_dir / "config.json", num_threads=threads)
        latency[name] = measure_latency(engine, list(TRANSCRIPT_SNIPPETS) * 4, latency_runs)
    return {
        "model": results["model"],
        "n_parameters": results["n_parameters"],
        "n_train": results["n_train"],
        "train_seconds": results["train_seconds"],
        "best_epoch": results["best_epoch"],
        "val_selection_score": results["best_selection_score"],
        "val_f1_macro": {k: v["f1_macro"] for k, v in results["val_metrics"].items()},
        "test_f1_macro": {k: v["f1_macro"] for k, v in results["test_metrics"].items()},
        "test_accuracy": {k: v["accuracy"] for k, v in results["test_metrics"].items()},
        "size_mb": {"fp32": size_mb(fp32), "int8": size_mb(int8)},
        "latency_single_snippet": {k: {m: v[m] for m in ("p50_ms", "p95_ms", "p99_ms")} for k, v in latency.items()},
        "int8_meets_latency_target": latency["int8"]["meets_target"],
    }


def compare(run_dirs: List[Path], latency_runs: int = 200, threads: int = 4) -> Dict:
    rows = {run.name: profile_run(run, latency_runs, threads) for run in run_dirs}
    eligible = {k: v for k, v in rows.items() if v["int8_meets_latency_target"]} or rows
    recommended = max(eligible, key=lambda k: eligible[k]["val_selection_score"])
    return {"selection_rule": f"best validation score among INT8 models with P95 < {TARGET_P95_MS:.0f} ms",
            "recommended": recommended, "models": rows, "latency_threads": threads}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare toxicity model candidates.")
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--latency-runs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    report = compare(args.runs, args.latency_runs, args.threads)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"{'model':<12}{'val score':>10}{'test F1 clean':>15}{'test F1 asr':>13}{'int8 MB':>9}{'p95 ms':>9}")
    for name, row in report["models"].items():
        print(f"{name:<12}{row['val_selection_score']:>10.4f}{row['test_f1_macro']['clean']:>15.4f}"
              f"{row['test_f1_macro']['asr_noisy']:>13.4f}{row['size_mb']['int8']:>9.1f}"
              f"{row['latency_single_snippet']['int8']['p95_ms']:>9.1f}")
    print(f"recommended: {report['recommended']}")


if __name__ == "__main__":
    main()
