"""
benchmark_toxicity.py
======================
S.H.I.E.L.D. Toxicity Classification Latency & RAM Benchmark Suite.

Verifies CPU inference latency requirements (< 80 ms per text batch),
peak RAM memory utilization, and throughput.

Usage:
    python -m shield_models.benchmarks.benchmark_toxicity
    python -m shield_models.benchmarks.benchmark_toxicity --runs 200
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Dict, Any

import numpy as np

from shield_models.inference.toxicity_inference import ToxicityInference

logger = logging.getLogger(__name__)

# ─── Optional psutil ──────────────────────────────────────────────────────────
try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PSUTIL_AVAILABLE = False


class ToxicityBenchmark:
    """Automated Benchmark runner for Toxicity Classification."""

    def __init__(self, target_latency_ms: float = 80.0, num_runs: int = 100) -> None:
        self.target_latency_ms = target_latency_ms
        self.num_runs = num_runs
        self.inference_engine = ToxicityInference()

    def run_benchmark(self) -> Dict[str, Any]:
        """Run latency, throughput, and memory footprint benchmark."""
        logger.info("Starting Toxicity Latency Benchmark (%d runs)...", self.num_runs)

        test_text = "This is a sample live transcript text chunk for real-time toxicity detection benchmarking."

        # Warm-up run
        _ = self.inference_engine.predict(test_text)

        latencies_ms = []
        for _ in range(self.num_runs):
            t0 = time.perf_counter()
            _ = self.inference_engine.predict(test_text)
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
            "model": "Toxicity_DistilBERT",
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
    parser = argparse.ArgumentParser(description="Benchmark Toxicity Latency")
    parser.add_argument("--runs", type=int, default=100, help="Number of iterations.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    bm = ToxicityBenchmark(num_runs=args.runs)
    res = bm.run_benchmark()

    print("\n" + "=" * 50)
    print("    S.H.I.E.L.D. TOXICITY BENCHMARK RESULTS")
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
