"""
intercept_evaluation.py
───────────────────────
Intercept effectiveness evaluator for S.H.I.E.L.D. Phase 2.

Computes:
  - Miss rate:       toxic segments that left the buffer before intercept
  - False-mute rate: safe segments incorrectly intercepted (requires ground truth)
  - Buffer trade-off table: miss rate vs false-mute rate at 1.5s / 2.0s / 2.5s buffer lengths

Expected input: a JSONL file where each line is an intercept event record.
See InterceptRecord for the schema.

Usage::

    python -m evaluation.intercept_evaluation --events-file events.jsonl
    python -m evaluation.intercept_evaluation --events-file events.jsonl --output report.json
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import json
from pathlib import Path
import typing


@dataclasses.dataclass
class InterceptRecord:
    """A single intercept event emitted by the native shell or backend."""
    chunk_index: int
    action: str             # "mute" | "mask" | "allow" | "warn" | "flag_for_review"
    outcome: str            # "intercepted" | "pass_through" | "late" | "no_decision"
    total_latency_ms: float # Pipeline latency for this chunk
    ground_truth_label: str # "toxic" | "safe" — required for false-mute/miss-rate
    buffer_length_ms: float # Buffer configuration used for this session
    capture_timestamp: float
    decision_timestamp: float


def load_events(events_file: Path) -> list[InterceptRecord]:
    """Loads InterceptRecords from a JSONL file.
    
    Args:
        events_file: Path to the JSONL file.
        
    Returns:
        List of InterceptRecord objects.
    """
    events = []
    with open(events_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                events.append(InterceptRecord(**data))
    return events


def compute_miss_rate(events: list[InterceptRecord]) -> float:
    """Computes the miss rate (late intercepts of toxic segments).
    
    Args:
        events: List of InterceptRecord events.
        
    Returns:
        Miss rate as a float [0.0 - 1.0].
    """
    total_toxic = sum(1 for e in events if e.ground_truth_label == "toxic")
    miss_count = sum(1 for e in events if e.outcome == "late" and e.ground_truth_label == "toxic")
    return miss_count / total_toxic if total_toxic > 0 else 0.0


def compute_false_mute_rate(events: list[InterceptRecord]) -> float:
    """Computes the false mute rate (incorrect intercepts of safe segments).
    
    Args:
        events: List of InterceptRecord events.
        
    Returns:
        False mute rate as a float [0.0 - 1.0].
    """
    total_safe = sum(1 for e in events if e.ground_truth_label == "safe")
    false_mute_count = sum(
        1 for e in events 
        if e.outcome == "intercepted" and e.action in {"mute", "mask"} and e.ground_truth_label == "safe"
    )
    return false_mute_count / total_safe if total_safe > 0 else 0.0


def compute_buffer_tradeoff(events: list[InterceptRecord], buffer_lengths_ms: list[float]) -> list[dict]:
    """Computes trade-offs for different buffer lengths.
    
    Args:
        events: List of InterceptRecord events.
        buffer_lengths_ms: Target buffer lengths to evaluate.
        
    Returns:
        List of dictionaries containing trade-off metrics.
    """
    results = []
    for buffer_length in buffer_lengths_ms:
        subset = [e for e in events if abs(e.buffer_length_ms - buffer_length) < 100.0]
        results.append({
            "buffer_ms": buffer_length,
            "miss_rate": compute_miss_rate(subset),
            "false_mute_rate": compute_false_mute_rate(subset),
            "n_events": len(subset),
        })
    return results


def format_evaluation_report(events: list[InterceptRecord], tradeoff: list[dict]) -> str:
    """Formats evaluation metrics into an ASCII report.
    
    Args:
        events: List of InterceptRecord events.
        tradeoff: Trade-off metrics list.
        
    Returns:
        Formatted ASCII report.
    """
    overall_miss = compute_miss_rate(events)
    overall_false_mute = compute_false_mute_rate(events)
    
    report = []
    report.append("="*60)
    report.append(" S.H.I.E.L.D. INTERCEPT EVALUATION REPORT")
    report.append("="*60)
    report.append(f"Total Events Analyzed: {len(events)}")
    report.append(f"Overall Miss Rate:       {overall_miss:.2%}")
    report.append(f"Overall False-Mute Rate: {overall_false_mute:.2%}")
    report.append("")
    report.append("Buffer-Length Trade-off:")
    report.append("  Buffer (ms) | Miss Rate | False-Mute Rate | N Events")
    report.append("  ------------|-----------|-----------------|----------")
    for t in tradeoff:
        report.append(f"  {t['buffer_ms']:<11.1f} | {t['miss_rate']:<9.2%} | {t['false_mute_rate']:<15.2%} | {t['n_events']}")
    report.append("")
    report.append("Definitions:")
    report.append("  * Miss rate = toxic segments that left the buffer before intercept.")
    report.append("  * False-mute rate = safe segments incorrectly intercepted.")
    report.append("="*60)
    
    return "\n".join(report)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Intercept Evaluation")
    parser.add_argument("--events-file", type=Path, required=True, help="Path to events.jsonl")
    parser.add_argument("--output", type=Path, help="Path to output report.json")
    args = parser.parse_args()
    
    try:
        events = load_events(args.events_file)
        tradeoffs = compute_buffer_tradeoff(events, [1500.0, 2000.0, 2500.0])
        report = format_evaluation_report(events, tradeoffs)
        print(report)
        
        if args.output:
            data = {
                "overall": {
                    "miss_rate": compute_miss_rate(events),
                    "false_mute_rate": compute_false_mute_rate(events),
                    "total_events": len(events)
                },
                "tradeoffs": tradeoffs
            }
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"\nReport written to {args.output}")
            
    except Exception as e:
        import sys
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
