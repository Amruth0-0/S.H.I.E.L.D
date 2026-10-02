"""
latency_analysis.py
───────────────────
Post-run latency analysis for the S.H.I.E.L.D. moderation pipeline.

This script:
  1. Parses [LATENCY] JSON lines from a log file.
  2. Computes p50 / p95 / p99 end-to-end latency.
  3. Breaks down latency by pipeline stage.
  4. Groups results by pipeline path (allow_fast | asr_fallback | full).
  5. Recommends a buffer length based on p99 total_latency_ms.
  6. Prints a formatted report suitable for inclusion in the research paper.

Usage::

    python -m evaluation.latency_analysis --log-file path/to/shield.log
    python -m evaluation.latency_analysis --log-file path/to/shield.log --output report.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import typing
from pathlib import Path


def parse_latency_records(log_file: Path) -> list[dict]:
    """Reads log file and extracts LATENCY records.
    
    Args:
        log_file: Path to the log file.
        
    Returns:
        List of parsed latency dictionaries.
        
    Raises:
        ValueError: If no [LATENCY] records are found.
    """
    records = []
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if "[LATENCY] " in line:
                try:
                    json_str = line.split("[LATENCY] ")[1].strip()
                    records.append(json.loads(json_str))
                except (IndexError, json.JSONDecodeError):
                    continue
    if not records:
        raise ValueError(f"No [LATENCY] records found in {log_file}")
    return records


def compute_percentile(values: list[float], pct: float) -> float:
    """Computes pure Python percentile (nearest rank method).
    
    Args:
        values: List of float values.
        pct: Percentile (0 to 100).
        
    Returns:
        The value at the specified percentile.
        
    Raises:
        ValueError: If values list is empty.
    """
    if not values:
        raise ValueError("Cannot compute percentile of an empty list")
    sorted_values = sorted(values)
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = int(k)
    c = f + 1
    if f == c or c >= len(sorted_values):
        return sorted_values[f]
    return sorted_values[f] + (k - f) * (sorted_values[c] - sorted_values[f])


def analyze(records: list[dict]) -> dict:
    """Analyzes latency records and computes statistics.
    
    Args:
        records: List of parsed latency records.
        
    Returns:
        Dictionary containing overall and per-stage latency statistics.
    """
    overall_total = [r.get("total_latency_ms", 0.0) for r in records]
    overall_ser = [r.get("ser_latency_ms", 0.0) for r in records]
    overall_asr = [r.get("asr_latency_ms", 0.0) for r in records]
    overall_toxicity = [r.get("toxicity_latency_ms", 0.0) for r in records]

    p99_total_ms = compute_percentile(overall_total, 99.0) if overall_total else 0.0
    recommended_buffer = max(1500.0, min(3000.0, p99_total_ms * 1.2))

    by_pipeline_path: dict[str, dict] = {}
    paths = {r.get("pipeline_path") for r in records if "pipeline_path" in r}
    for p in paths:
        path_totals = [r.get("total_latency_ms", 0.0) for r in records if r.get("pipeline_path") == p]
        if path_totals:
            by_pipeline_path[p] = {
                "count": len(path_totals),
                "p99_total_ms": compute_percentile(path_totals, 99.0)
            }

    return {
        "sample_count": len(records),
        "overall_latency": {
            "p50": compute_percentile(overall_total, 50.0),
            "p95": compute_percentile(overall_total, 95.0),
            "p99": p99_total_ms,
        },
        "by_stage": {
            "ser": {
                "p50": compute_percentile(overall_ser, 50.0) if overall_ser else 0.0,
                "p95": compute_percentile(overall_ser, 95.0) if overall_ser else 0.0,
                "p99": compute_percentile(overall_ser, 99.0) if overall_ser else 0.0,
            },
            "asr": {
                "p50": compute_percentile(overall_asr, 50.0) if overall_asr else 0.0,
                "p95": compute_percentile(overall_asr, 95.0) if overall_asr else 0.0,
                "p99": compute_percentile(overall_asr, 99.0) if overall_asr else 0.0,
            },
            "toxicity": {
                "p50": compute_percentile(overall_toxicity, 50.0) if overall_toxicity else 0.0,
                "p95": compute_percentile(overall_toxicity, 95.0) if overall_toxicity else 0.0,
                "p99": compute_percentile(overall_toxicity, 99.0) if overall_toxicity else 0.0,
            },
        },
        "by_pipeline_path": by_pipeline_path,
        "recommended_buffer_ms": recommended_buffer,
    }


def format_report(analysis: dict) -> str:
    """Formats analysis dictionary into ASCII report.
    
    Args:
        analysis: Analysis dictionary.
        
    Returns:
        Formatted ASCII report.
    """
    report = []
    report.append("="*50)
    report.append(" S.H.I.E.L.D. LATENCY ANALYSIS REPORT")
    report.append("="*50)
    report.append(f"Sample Count: {analysis['sample_count']}")
    report.append("")
    report.append("Overall Latency (ms):")
    report.append(f"  p50: {analysis['overall_latency']['p50']:.2f}")
    report.append(f"  p95: {analysis['overall_latency']['p95']:.2f}")
    report.append(f"  p99: {analysis['overall_latency']['p99']:.2f}")
    report.append("")
    report.append("Per-Stage Latency (ms):")
    report.append("  Stage      | p50     | p95     | p99")
    report.append("  -----------|---------|---------|---------")
    for stage, stats in analysis['by_stage'].items():
        report.append(f"  {stage:<10} | {stats['p50']:<7.2f} | {stats['p95']:<7.2f} | {stats['p99']:<7.2f}")
    report.append("")
    report.append("By Pipeline Path:")
    for path, stats in analysis['by_pipeline_path'].items():
        report.append(f"  {path}: Count={stats['count']}, p99 Total={stats['p99_total_ms']:.2f} ms")
    report.append("")
    report.append("Recommendation:")
    report.append(f"  Buffer Length: {analysis['recommended_buffer_ms']:.2f} ms")
    report.append("  (Based on p99 total latency + 20% headroom, clamped between 1500 and 3000 ms)")
    report.append("="*50)
    return "\n".join(report)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Latency Analysis")
    parser.add_argument("--log-file", type=Path, required=True, help="Path to shield.log")
    parser.add_argument("--output", type=Path, help="Path to output report.json")
    args = parser.parse_args()

    try:
        records = parse_latency_records(args.log_file)
        analysis = analyze(records)
        report = format_report(analysis)
        print(report)

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2)
            print(f"\nReport written to {args.output}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
