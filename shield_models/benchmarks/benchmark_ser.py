"""
benchmark_ser.py
================
S.H.I.E.L.D. SER Model Benchmark Script

Measures CPU inference latency, memory footprint, and throughput for:
  - FP32 ONNX model   (ser_model.onnx)
  - INT8 ONNX model   (ser_model_int8.onnx)
  - PyTorch model     (best_ser_model.pt)

Target latency: < 30 ms per sample (CPU, single inference)

Usage
-----
    python -m shield_models.benchmarks.benchmark_ser
    python -m shield_models.benchmarks.benchmark_ser --n-runs 200 --batch-size 1

Output
------
    Prints a formatted table and saves results to:
    shield_models/exported/benchmark_ser_report.json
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
_N_MFCC = 39
_N_FRAMES = 94
_TARGET_LATENCY_MS = 30.0   # project acceptance criterion
_WARMUP_RUNS = 5


# ─── Benchmark utilities ──────────────────────────────────────────────────────

def _make_dummy_input(batch_size: int = 1) -> np.ndarray:
    """Create a dummy MFCC feature tensor for benchmarking."""
    return np.random.randn(batch_size, _N_MFCC, _N_FRAMES).astype(np.float32)


def _benchmark_onnx_session(
    session,
    dummy: np.ndarray,
    n_runs: int,
) -> Dict:
    """Measure latency statistics for a single-sample ONNX session.

    Args:
        session: onnxruntime.InferenceSession already loaded.
        dummy: Input numpy array ``(1, n_mfcc, n_frames)``.
        n_runs: Number of timed runs.

    Returns:
        Dict with ``mean_ms``, ``p50_ms``, ``p95_ms``, ``p99_ms``, ``std_ms``.
    """
    inp = {"features": dummy}

    # Warmup
    for _ in range(_WARMUP_RUNS):
        session.run(None, inp)

    times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, inp)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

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
    """Run ``fn()`` once and return peak memory increase in MB."""
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / (1024 ** 2), 2)


def _model_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 ** 2), 2)


# ─── Per-model benchmarks ─────────────────────────────────────────────────────

def benchmark_onnx(
    onnx_path: Path,
    label: str,
    n_runs: int = 100,
    batch_size: int = 1,
) -> Dict:
    """Benchmark a single ONNX SER model.

    Args:
        onnx_path: Path to the ``.onnx`` file.
        label: Human-readable label (e.g. ``'FP32'``, ``'INT8'``).
        n_runs: Number of timed inference runs.
        batch_size: Batch size for dummy input.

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
    dummy = _make_dummy_input(batch_size)
    latency = _benchmark_onnx_session(session, dummy, n_runs)

    peak_mb = _measure_peak_memory_mb(lambda: session.run(None, {"features": dummy}))
    size_mb = _model_size_mb(onnx_path)
    meets_target = latency["mean_ms"] < _TARGET_LATENCY_MS

    result = {
        "label": label,
        "model_path": str(onnx_path),
        "size_mb": size_mb,
        "latency": latency,
        "peak_memory_mb": peak_mb,
        "throughput_samples_per_sec": round(1000.0 / latency["mean_ms"], 1),
        "meets_target_30ms": meets_target,
        "status": "ok",
    }
    _print_result(result)
    return result


def benchmark_pytorch(
    checkpoint_path: Path,
    label: str = "PyTorch (FP32)",
    n_runs: int = 100,
) -> Dict:
    """Benchmark the PyTorch SER model checkpoint.

    Args:
        checkpoint_path: Path to ``best_ser_model.pt``.
        label: Human-readable label.
        n_runs: Number of timed inference runs.

    Returns:
        Benchmark results dictionary.
    """
    try:
        import torch
        from shield_models.training.ser_model import build_ser_model
    except ImportError as exc:
        logger.warning("PyTorch not available: %s", exc)
        return {"label": label, "status": "torch_not_available"}

    if not checkpoint_path.exists():
        logger.warning("PyTorch checkpoint not found, skipping: %s", checkpoint_path)
        return {"label": label, "status": "file_not_found", "path": str(checkpoint_path)}

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    model = build_ser_model(
        arch=ckpt.get("arch", "cnn_lstm"),
        n_features=ckpt.get("n_features", _N_MFCC),
        hidden_dim=ckpt.get("hidden_dim", 256),
        dropout=ckpt.get("dropout", 0.3),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.from_numpy(_make_dummy_input(1))

    # Warmup
    with torch.no_grad():
        for _ in range(_WARMUP_RUNS):
            model(dummy)

    times_ms: List[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(dummy)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    latency = {
        "mean_ms":  round(float(arr.mean()), 3),
        "p50_ms":   round(float(np.percentile(arr, 50)), 3),
        "p95_ms":   round(float(np.percentile(arr, 95)), 3),
        "p99_ms":   round(float(np.percentile(arr, 99)), 3),
        "std_ms":   round(float(arr.std()), 3),
        "n_runs":   n_runs,
    }
    size_mb = _model_size_mb(checkpoint_path)
    meets_target = latency["mean_ms"] < _TARGET_LATENCY_MS

    result = {
        "label": label,
        "model_path": str(checkpoint_path),
        "size_mb": size_mb,
        "latency": latency,
        "throughput_samples_per_sec": round(1000.0 / latency["mean_ms"], 1),
        "meets_target_30ms": meets_target,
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
    meets = "✓" if result.get("meets_target_30ms") else "✗"
    print(
        f"  [{label:20s}]  "
        f"mean={lat['mean_ms']:6.2f}ms  "
        f"p95={lat['p95_ms']:6.2f}ms  "
        f"size={result['size_mb']:5.1f}MB  "
        f"throughput={result['throughput_samples_per_sec']:6.1f}/s  "
        f"target<30ms {meets}"
    )


# ─── Full benchmark suite ─────────────────────────────────────────────────────

def run_ser_benchmark(
    exported_dir: Path,
    n_runs: int = 100,
    batch_size: int = 1,
) -> Dict:
    """Run the complete SER benchmark suite.

    Args:
        exported_dir: Directory containing model files.
        n_runs: Timed inference runs per model.
        batch_size: Input batch size.

    Returns:
        Combined report dictionary saved to ``benchmark_ser_report.json``.
    """
    print("\n" + "=" * 70)
    print("  S.H.I.E.L.D. SER Benchmark  (target: mean latency < 30 ms)")
    print("=" * 70)
    print(f"  Input: ({batch_size}, {_N_MFCC}, {_N_FRAMES})  |  {n_runs} timed runs\n")

    results = []

    results.append(benchmark_onnx(
        exported_dir / "ser_model.onnx", "ONNX FP32", n_runs, batch_size
    ))
    results.append(benchmark_onnx(
        exported_dir / "ser_model_int8.onnx", "ONNX INT8", n_runs, batch_size
    ))
    results.append(benchmark_pytorch(
        exported_dir / "best_ser_model.pt", "PyTorch FP32", n_runs
    ))

    report = {
        "target_latency_ms": _TARGET_LATENCY_MS,
        "n_runs": n_runs,
        "batch_size": batch_size,
        "results": results,
    }

    out_path = exported_dir / "benchmark_ser_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Report saved → {out_path}")
    print("=" * 70)
    return report


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="S.H.I.E.L.D. SER Model Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--exported-dir",
                        default="shield_models/exported",
                        help="Directory containing exported model files.")
    parser.add_argument("--n-runs", type=int, default=100,
                        help="Number of timed inference runs per model.")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Input batch size.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        level=logging.DEBUG if args.verbose else logging.WARNING,
    )

    run_ser_benchmark(
        exported_dir=Path(args.exported_dir),
        n_runs=args.n_runs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
