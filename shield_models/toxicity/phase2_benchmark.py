"""
benchmark_toxicity.py
=====================
CPU latency, throughput and memory benchmark for the deployed toxicity model.

Measures cold start (model load + first call) and warm per-call latency over transcript-like
snippets of 4-60 words, for single snippets (the live pipeline's case) and small batches.
The acceptance target is P95 < 80 ms per call on CPU.

Writes ``shield_models/exported/phase2/phase2/toxicity_benchmark.json``.

Usage:
    python -m shield_models.toxicity.phase2_benchmark
    python -m shield_models.toxicity.phase2_benchmark --runs 500 --threads 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from shield_models.toxicity.phase2_inference import ToxicityInference

TARGET_P95_MS = 80.0
OUTPUT_PATH = Path("shield_models/exported/phase2/phase2/toxicity_benchmark.json")

# Snippets shaped like a 2-6 s Whisper window: lowercase-ish, fillers, no punctuation guarantees.
TRANSCRIPT_SNIPPETS: Sequence[str] = (
    "okay can you hear me now",
    "um i think we should just restart the server and see",
    "shut up you are so useless honestly",
    "yeah no i was saying the build failed again on main because of the type errors",
    "if you say that one more time i swear i will find you and you will regret it",
    "thanks everyone for joining the call today lets go through the agenda quickly and then "
    "we can talk about the demo for friday and who is presenting which part of the pipeline",
    "you people are disgusting and should not be allowed anywhere near this project",
    "uh sorry my mic was muted can you repeat the last part about the latency numbers",
)


def percentiles(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)), "mean_ms": float(arr.mean()), "max_ms": float(arr.max())}


def measure_latency(engine: ToxicityInference, texts: Sequence[str], runs: int, batch_size: int = 1,
                    warmup: int = 10) -> Dict[str, float]:
    """Wall-clock latency of ``predict_batch`` calls cycling through ``texts``."""
    batches = [list(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
    batches = [b for b in batches if len(b) == batch_size] or [list(texts[:batch_size])]
    for i in range(warmup):
        engine.predict_batch(batches[i % len(batches)])
    samples = []
    for i in range(runs):
        start = time.perf_counter()
        engine.predict_batch(batches[i % len(batches)])
        samples.append((time.perf_counter() - start) * 1000.0)
    stats = percentiles(samples)
    stats.update({"batch_size": batch_size, "runs": runs, "throughput_snippets_per_s":
                  batch_size * 1000.0 / stats["mean_ms"], "meets_target": stats["p95_ms"] < TARGET_P95_MS})
    return stats


def rss_mb() -> Optional[float]:
    try:
        import psutil  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return None
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def run_benchmark(model_path: Optional[str] = None, runs: int = 300, threads: Optional[int] = None,
                  batch_sizes: Sequence[int] = (1, 4, 8)) -> Dict:
    load_start = time.perf_counter()
    engine = ToxicityInference(model_path=model_path, num_threads=threads)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    first_start = time.perf_counter()
    engine.predict(TRANSCRIPT_SNIPPETS[0])
    first_ms = (time.perf_counter() - first_start) * 1000.0

    texts = list(TRANSCRIPT_SNIPPETS) * 4
    results = {
        "model_path": str(engine.model_path),
        "model_size_mb": round(Path(engine.model_path).stat().st_size / 1e6, 2),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpu_count": os.cpu_count(), "ort_threads": threads or min(4, os.cpu_count() or 1)},
        "cold_start": {"load_ms": load_ms, "first_call_ms": first_ms},
        "by_batch_size": {str(bs): measure_latency(engine, texts, runs, bs) for bs in batch_sizes},
        "rss_mb": rss_mb(),
        "target_p95_ms": TARGET_P95_MS,
    }
    results["meets_latency_target"] = results["by_batch_size"]["1"]["meets_target"]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark toxicity classifier latency on CPU.")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    results = run_benchmark(args.model_path, args.runs, args.threads)
    args.output.write_text(json.dumps(results, indent=2))
    single = results["by_batch_size"]["1"]
    print(f"model {results['model_path']} ({results['model_size_mb']} MB)")
    print(f"cold start: load {results['cold_start']['load_ms']:.0f} ms, first call {results['cold_start']['first_call_ms']:.1f} ms")
    for bs, stats in results["by_batch_size"].items():
        print(f"batch {bs}: p50 {stats['p50_ms']:.1f} ms, p95 {stats['p95_ms']:.1f} ms, p99 {stats['p99_ms']:.1f} ms")
    print(f"P95 < {TARGET_P95_MS:.0f} ms (single snippet): {'PASS' if single['meets_target'] else 'FAIL'}")


if __name__ == "__main__":
    main()
