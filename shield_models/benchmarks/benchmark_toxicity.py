"""
benchmark_toxicity.py
=====================
S.H.I.E.L.D. Toxicity Model Benchmark Script

Measures CPU inference latency, memory footprint, and throughput for:
  - FP32 ONNX model   (toxicity_model.onnx)
  - INT8 ONNX model   (toxicity_model_int8.onnx)
  - PyTorch/HuggingFace model (best_toxicity_model/)

Target latency: < 80 ms per sample (CPU, single inference)

Usage
-----
    python -m shield_models.benchmarks.benchmark_toxicity
    python -m shield_models.benchmarks.benchmark_toxicity --n-runs 100 --seq-len 64

Output
------
    Prints a formatted table and saves results to:
    shield_models/exported/benchmark_toxicity_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
_DEFAULT_SEQ_LEN = 128
_TARGET_LATENCY_MS = 80.0   # project acceptance criterion
_WARMUP_RUNS = 5
_DEFAULT_MODEL = "distilbert-base-uncased"


# ─── Benchmark utilities ──────────────────────────────────────────────────────

def _make_dummy_inputs(seq_len: int = _DEFAULT_SEQ_LEN) -> Dict[str, np.ndarray]:
    """Create dummy tokenized inputs for benchmarking."""
    return {
        "input_ids": np.ones((1, seq_len), dtype=np.int64),
        "attention_mask": np.ones((1, seq_len), dtype=np.int64),
    }


def _latency_stats(times_ms: List[float], n_runs: int) -> Dict:
    arr = np.array(times_ms)
    return {
        "mean_ms":  round(float(arr.mean()), 3),
        "p50_ms":   round(float(np.percentile(arr, 50)), 3),
        "p95_ms":   round(float(np.percentile(arr, 95)), 3),
        "p99_ms":   round(float(np.percentile(arr, 99)), 3),
        "std_ms":   round(float(arr.std()), 3),
        "min_ms":   round(float(arr.min()), 3),
        "max_ms":   round(float(arr.max()), 3),
        "n_runs":   n_runs,
    }


def _measure_peak_memory_mb(fn) -> float:
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / (1024 ** 2), 2)


def _model_size_mb(path: Path) -> float:
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / (1024 ** 2), 2)
    return round(path.stat().st_size / (1024 ** 2), 2)


# ─── Per-model benchmarks ─────────────────────────────────────────────────────

def benchmark_onnx(
    onnx_path: Path,
    label: str,
    n_runs: int = 100,
    seq_len: int = _DEFAULT_SEQ_LEN,
) -> Dict:
    """Benchmark a single ONNX toxicity model.

    Args:
        onnx_path: Path to the ``.onnx`` file.
        label: Human-readable label (e.g. ``'FP32'``, ``'INT8'``).
        n_runs: Number of timed inference runs.
        seq_len: Token sequence length for dummy input.

    Returns:
        Benchmark results dictionary.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("onnxruntime required: pip install onnxruntime") from exc

    if not onnx_path.exists():
        logger.warning("ONNX model not found, skipping: %s", onnx_path)
        return {"label": label, "status": "file_not_found", "path": str(onnx_path)}

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    dummy = _make_dummy_inputs(seq_len)

    # Warmup
    for _ in range(_WARMUP_RUNS):
        session.run(None, dummy)

    times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, dummy)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    latency = _latency_stats(times_ms, n_runs)
    peak_mb = _measure_peak_memory_mb(lambda: session.run(None, dummy))
    size_mb = _model_size_mb(onnx_path)
    meets_target = latency["mean_ms"] < _TARGET_LATENCY_MS

    result = {
        "label": label,
        "model_path": str(onnx_path),
        "size_mb": size_mb,
        "seq_len": seq_len,
        "latency": latency,
        "peak_memory_mb": peak_mb,
        "throughput_samples_per_sec": round(1000.0 / latency["mean_ms"], 1),
        "meets_target_80ms": meets_target,
        "status": "ok",
    }
    _print_result(result)
    return result


def benchmark_pytorch(
    checkpoint_dir: Path,
    label: str = "PyTorch (HuggingFace)",
    model_name: str = _DEFAULT_MODEL,
    n_runs: int = 100,
    seq_len: int = _DEFAULT_SEQ_LEN,
) -> Dict:
    """Benchmark the HuggingFace PyTorch toxicity model.

    Args:
        checkpoint_dir: Path to saved HuggingFace checkpoint directory.
        label: Human-readable label.
        model_name: Base model name for architecture (used if checkpoint missing).
        n_runs: Number of timed inference runs.
        seq_len: Token sequence length for dummy input.

    Returns:
        Benchmark results dictionary.
    """
    try:
        import torch
        from transformers import AutoModelForSequenceClassification
    except ImportError as exc:
        logger.warning("PyTorch/transformers not available: %s", exc)
        return {"label": label, "status": "torch_not_available"}

    # Try loading from checkpoint, fall back to base model for benchmark
    load_path = str(checkpoint_dir) if checkpoint_dir.exists() else model_name
    if not checkpoint_dir.exists():
        logger.warning(
            "Checkpoint not found at %s. Benchmarking base model '%s'.",
            checkpoint_dir, model_name
        )

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            load_path, num_labels=2, ignore_mismatched_sizes=True
        )
    except Exception as exc:  # noqa: BLE001
        return {"label": label, "status": f"load_error: {exc}"}

    model.eval()

    import torch as _torch
    dummy_ids = _torch.ones(1, seq_len, dtype=_torch.long)
    dummy_mask = _torch.ones(1, seq_len, dtype=_torch.long)

    # Warmup
    with _torch.no_grad():
        for _ in range(_WARMUP_RUNS):
            model(input_ids=dummy_ids, attention_mask=dummy_mask)

    times_ms: List[float] = []
    with _torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(input_ids=dummy_ids, attention_mask=dummy_mask)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    latency = _latency_stats(times_ms, n_runs)
    size_mb = _model_size_mb(checkpoint_dir) if checkpoint_dir.exists() else 0.0
    meets_target = latency["mean_ms"] < _TARGET_LATENCY_MS

    result = {
        "label": label,
        "model_path": str(checkpoint_dir),
        "size_mb": size_mb,
        "seq_len": seq_len,
        "latency": latency,
        "throughput_samples_per_sec": round(1000.0 / latency["mean_ms"], 1),
        "meets_target_80ms": meets_target,
        "status": "ok",
    }
    _print_result(result)
    return result


# ─── Pretty printer ───────────────────────────────────────────────────────────

def _print_result(result: Dict) -> None:
    label = result.get("label", "?")
    status = result.get("status", "ok")
    if status != "ok":
        print(f"  [{label}]  ⚠  {status}")
        return
    lat = result["latency"]
    meets = "✓" if result.get("meets_target_80ms") else "✗"
    print(
        f"  [{label:25s}]  "
        f"mean={lat['mean_ms']:7.2f}ms  "
        f"p95={lat['p95_ms']:7.2f}ms  "
        f"size={result['size_mb']:6.1f}MB  "
        f"throughput={result['throughput_samples_per_sec']:6.1f}/s  "
        f"target<80ms {meets}"
    )


# ─── Full benchmark suite ─────────────────────────────────────────────────────

def run_toxicity_benchmark(
    exported_dir: Path,
    n_runs: int = 100,
    seq_len: int = _DEFAULT_SEQ_LEN,
) -> Dict:
    """Run the complete Toxicity benchmark suite.

    Args:
        exported_dir: Directory containing model files.
        n_runs: Timed inference runs per model.
        seq_len: Token sequence length.

    Returns:
        Combined report dictionary saved to ``benchmark_toxicity_report.json``.
    """
    print("\n" + "=" * 75)
    print("  S.H.I.E.L.D. Toxicity Benchmark  (target: mean latency < 80 ms)")
    print("=" * 75)
    print(f"  Input: (1, {seq_len})  |  {n_runs} timed runs\n")

    results = []
    results.append(benchmark_onnx(
        exported_dir / "toxicity_model.onnx",
        "ONNX FP32", n_runs, seq_len
    ))
    results.append(benchmark_onnx(
        exported_dir / "toxicity_model_int8.onnx",
        "ONNX INT8", n_runs, seq_len
    ))
    results.append(benchmark_pytorch(
        exported_dir / "best_toxicity_model",
        "PyTorch HuggingFace", n_runs=n_runs, seq_len=seq_len
    ))

    report = {
        "target_latency_ms": _TARGET_LATENCY_MS,
        "n_runs": n_runs,
        "seq_len": seq_len,
        "results": results,
    }

    out_path = exported_dir / "benchmark_toxicity_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Report saved → {out_path}")
    print("=" * 75)
    return report


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. Toxicity Model Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--exported-dir",
                        default="shield_models/exported",
                        help="Directory containing exported model files.")
    parser.add_argument("--n-runs", type=int, default=100,
                        help="Number of timed inference runs per model.")
    parser.add_argument("--seq-len", type=int, default=_DEFAULT_SEQ_LEN,
                        help="Token sequence length for dummy input.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=logging.DEBUG if args.verbose else logging.WARNING,
    )

    run_toxicity_benchmark(
        exported_dir=Path(args.exported_dir),
        n_runs=args.n_runs,
        seq_len=args.seq_len,
    )


if __name__ == "__main__":
    main()
