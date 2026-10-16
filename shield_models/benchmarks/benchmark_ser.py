"""
benchmark_ser.py
================
S.H.I.E.L.D. Speech Emotion Recognition (SER) Latency & RAM Benchmark.

Measures warm, batch-1 CPU latency of ``SERInference.predict`` (the exact
call the live pipeline makes) per audio chunk, for the int8 and fp32
single-file ONNX models.  The live pipeline runs SER on every 0.5 s speech
chunk, so that is the default window.

Usage:
    python -m shield_models.benchmarks.benchmark_ser
    python -m shield_models.benchmarks.benchmark_ser --runs 500 --window 1.0
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import time
from typing import Any, Dict

import numpy as np

from shield_models.inference.ser_inference import (
    SAMPLE_RATE,
    WHOLE_FALLBACK_PATH,
    WHOLE_MODEL_PATH,
    SERInference,
)

logger = logging.getLogger(__name__)

# ─── Optional psutil ──────────────────────────────────────────────────────────
try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PSUTIL_AVAILABLE = False

# Only the "whole" head ships both precisions; the "short" head has the same graph.
MODELS = {"int8": WHOLE_MODEL_PATH, "fp32": WHOLE_FALLBACK_PATH}


def cpu_name() -> str:
    """Human-readable CPU model (Linux /proc/cpuinfo, else platform)."""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


class SERBenchmark:
    """Warm per-chunk latency of one SER model."""

    def __init__(self, precision: str, window_s: float = 0.5, num_runs: int = 300, warmup: int = 20) -> None:
        self.precision = precision
        self.window_s = window_s
        self.num_runs = num_runs
        self.warmup = warmup
        self.inference_engine = SERInference(model_path=MODELS[precision], variant="whole")

    def run_benchmark(self) -> Dict[str, Any]:
        """Run the latency benchmark; a fresh noise chunk is used every call."""
        rng = np.random.default_rng(0)
        samples = int(self.window_s * SAMPLE_RATE)

        def chunk() -> np.ndarray:
            return (rng.standard_normal(samples) * 0.1).astype(np.float32)

        for _ in range(self.warmup):
            self.inference_engine.predict(chunk())

        latencies_ms = []
        for _ in range(self.num_runs):
            audio = chunk()
            t0 = time.perf_counter()
            self.inference_engine.predict(audio)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024) if _PSUTIL_AVAILABLE else 0.0
        p50 = float(np.percentile(latencies_ms, 50))
        return {
            "model": self.inference_engine.model_path.name,
            "precision": self.precision,
            "window_s": self.window_s,
            "num_runs": self.num_runs,
            "latency_p50_ms": round(p50, 1),
            "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
            "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 1),
            "rtf_p50": round(p50 / (self.window_s * 1000.0), 3),
            "ram_rss_mb": round(ram_mb, 1),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SER latency (int8 vs fp32)")
    parser.add_argument("--runs", type=int, default=300, help="Timed iterations per model.")
    parser.add_argument("--window", type=float, default=0.5, help="Chunk length in seconds.")
    parser.add_argument("--precision", choices=[*MODELS, "both"], default="both")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s  %(levelname)s — %(message)s")
    import onnxruntime as ort

    print(f"CPU: {cpu_name()} ({os.cpu_count()} logical cores), onnxruntime {ort.__version__}, "
          f"default intra-op threads, batch 1, warm")
    precisions = list(MODELS) if args.precision == "both" else [args.precision]
    for precision in precisions:
        res = SERBenchmark(precision, window_s=args.window, num_runs=args.runs).run_benchmark()
        print(f"  {res['model']:<24} {res['window_s']} s chunk: p50 {res['latency_p50_ms']} ms  "
              f"p95 {res['latency_p95_ms']} ms  p99 {res['latency_p99_ms']} ms  "
              f"RTF {res['rtf_p50']}  RSS {res['ram_rss_mb']} MB  (n={res['num_runs']})")


if __name__ == "__main__":
    main()
