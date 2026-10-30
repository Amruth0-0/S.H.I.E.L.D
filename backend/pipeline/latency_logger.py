"""
latency_logger.py
─────────────────
Structured per-stage latency logger for the S.H.I.E.L.D. moderation pipeline.

Every time a moderation decision is produced, a LatencyRecord is written to
the standard logger under the [LATENCY] prefix.  These records can be
collected from logs and fed into latency_analysis.py to compute p50/p95/p99
distribution metrics.

The logger is additive — it does not replace the existing [AUDIT] log; both
are emitted per decision.  LatencyRecord is a plain dataclass so it can be
serialized to JSON or written to a file easily.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import typing

from pipeline.decision_engine import ModerationDecision
from utils.logger import logger


@dataclasses.dataclass
class LatencyRecord:
    """Per-decision latency breakdown."""
    session_id: str
    chunk_index: int           # sequential chunk counter, 0-based; passed in by caller
    ser_latency_ms: float
    asr_latency_ms: float
    toxicity_latency_ms: float
    total_latency_ms: float
    action: str
    timestamp: float           # Unix epoch seconds
    pipeline_path: str         # "allow_fast" | "asr_fallback" | "full"


class LatencyLogger:
    """Emits structured latency records for every moderation decision.

    Usage::

        latency_logger = LatencyLogger()
        latency_logger.record(decision, chunk_index=42)
    """
    def __init__(self) -> None:
        pass

    def record(self, decision: ModerationDecision, chunk_index: int = 0) -> LatencyRecord:
        """Extract latency data from a ModerationDecision and emit a log entry.

        Args:
            decision:    Completed ModerationDecision from the pipeline.
            chunk_index: Sequential chunk number (caller responsibility to track).

        Returns:
            LatencyRecord for the caller to persist if needed.
        """
        # Determine pipeline_path from decision fields
        if not getattr(decision, "ser_triggered", True):
            pipeline_path = "allow_fast"
        elif getattr(decision, "asr_fallback", False):
            pipeline_path = "asr_fallback"
        else:
            pipeline_path = "full"

        record = LatencyRecord(
            session_id=getattr(decision, "session_id", ""),
            chunk_index=chunk_index,
            ser_latency_ms=getattr(decision, "ser_latency_ms", 0.0),
            asr_latency_ms=getattr(decision, "asr_latency_ms", 0.0),
            toxicity_latency_ms=getattr(decision, "toxicity_latency_ms", 0.0),
            total_latency_ms=getattr(decision, "total_latency_ms", 0.0),
            action=getattr(decision, "action", "allow"),
            timestamp=getattr(decision, "timestamp", time.time()),
            pipeline_path=pipeline_path,
        )

        logger.info(
            "[LATENCY] " + json.dumps(dataclasses.asdict(record))
        )
        return record


# Module-level singleton for convenient import
latency_logger = LatencyLogger()
