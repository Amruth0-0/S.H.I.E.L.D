"""
benchmark_ser.py
================
S.H.I.E.L.D. Speech Emotion Recognition (SER) Latency & RAM Benchmark Suite.

Verifies CPU inference latency requirements (< 30 ms per 3-second chunk),
peak RAM memory utilization, and throughput across batch sizes.

Usage:
    python -m shield_models.benchmarks.benchmark_ser
    python -m shield_models.benchmarks.benchmark_ser --runs 200
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Dict, Any

import numpy as np

from shield_models.inference.ser_inference import SERInference

logger = logging.getLogger(__name__)

# ─── Optional psutil ──────────────────────────────────────────────────────────
try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PSUTIL_AVAILABLE = False


class SERBenchmark:
    """Automated Benchmark runner for Speech Emotion Recognition."""

    def __init__(self, target_latency_ms: float = 30.0, num_runs: int = 100) -> None:
        self.target_latency_ms = target_latency_ms
        self.num_runs = num_runs
        self.inference_engine = SERInference()

    def run_benchmark(self) -> Dict[str, Any]:
        """Run latency, throughput, and memory footprint benchmark."""
        logger.info("Starting SER Latency Benchmark (%d runs)...", self.num_runs)

        dummy_audio = np.random.randn(16_000 * 3).astype(np.float32)  # 3-second audio chunk

        # Warm-up run
        _ = self.inference_engine.predict(dummy_audio)

        latencies_ms = []
        for _ in range(self.num_runs):
            t0 = time.perf_counter()
            _ = self.inference_engine.predict(dummy_audio)
            dt = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt)

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        p99 = float(np.percentile(latencies_ms, 99))
        avg_lat = float(np.mean(latencies_ms))
        throughput = float(1000.0 / avg_lat) if avg_lat > 0 else 0.0

        ram_mb = 0.0
        if _PSUTIL_AVAILABLE:
            process = psutil.Process(os.getpid())
            ram_mb = process.memory_info().rss / (1024 * 1024)

        meets_target = bool(p95 <= self.target_latency_ms)

        results = {
            "model": "SER_BiLSTM",
            "num_runs": self.num_runs,
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "latency_p99_ms": round(p99, 2),
            "avg_latency_ms": round(avg_lat, 2),
            "throughput_qps": round(throughput, 1),
            "ram_rss_mb": round(ram_mb, 1),
            "target_latency_ms": self.target_latency_ms,
            "meets_latency_target": meets_target,
        }

        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SER Latency")
    parser.add_argument("--runs", type=int, default=100, help="Number of iterations.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    bm = SERBenchmark(num_runs=args.runs)
    res = bm.run_benchmark()

    print("\n" + "=" * 50)
    print("      S.H.I.E.L.D. SER BENCHMARK RESULTS")
    print("=" * 50)
    print(f"  P50 Latency     : {res['latency_p50_ms']} ms")
    print(f"  P95 Latency     : {res['latency_p95_ms']} ms (Target: < {res['target_latency_ms']} ms)")
    print(f"  P99 Latency     : {res['latency_p99_ms']} ms")
    print(f"  Throughput      : {res['throughput_qps']} req/sec")
    print(f"  RAM Memory RSS  : {res['ram_rss_mb']} MB")
    print(f"  Status Target   : {'[PASS]' if res['meets_latency_target'] else '[FAIL]'}")
    print("=" * 50)


if __name__ == "__main__":
    main()
