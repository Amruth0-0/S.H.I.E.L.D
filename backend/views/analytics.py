"""Request and response shapes for /analytics."""

from __future__ import annotations

import math
from typing import Any, List, Optional

from pydantic import BaseModel

class TrendRow(BaseModel):
    date: Optional[str] = None
    week_start: Optional[str] = None
    action: str
    count: int


class TrendResponse(BaseModel):
    success: bool = True
    since: Optional[str]
    until: Optional[str]
    rows: List[dict]


class ActionTotalRow(BaseModel):
    action: str
    count: int
    pct: float


class ActionTotalsResponse(BaseModel):
    success: bool = True
    totals: List[dict]


class SessionSummaryRow(BaseModel):
    session_id: str
    user_id: Optional[int] = None
    created_at: Optional[str] = None
    ended_at: Optional[str] = None
    is_active: bool
    total_decisions: int = 0
    avg_emotion_conf: Optional[float] = None
    avg_toxicity_conf: Optional[float] = None
    avg_fusion_score: Optional[float] = None
    action_allow: int = 0
    action_warn: int = 0
    action_mute: int = 0
    action_mask: int = 0
    action_flag: int = 0
    dominant_action: Optional[str] = None


class SessionSummaryResponse(BaseModel):
    success: bool = True
    total_sessions: int
    rows: List[SessionSummaryRow]


def _is_missing(value: Any) -> bool:
    """True for None, NaN and NaT (pandas' placeholders for missing values)."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return type(value).__name__ == "NaTType"


def _summary_row(record: dict) -> SessionSummaryRow:
    """
    Convert one SessionSummaryAggregator record into a typed row.

    Sessions without decisions come back from the left join with NaN counts
    and averages; counts become 0 and averages null. Timestamps become ISO
    strings (NaT → null) and SQLite's 1/0 is_active becomes a bool.
    """
    row: dict = {}
    for key, value in record.items():
        if _is_missing(value):
            continue  # model default: 0 for counts, None otherwise
        if hasattr(value, "isoformat"):
            value = value.isoformat()
        elif key == "total_decisions" or key.startswith("action_") or key == "user_id":
            value = int(value)
        elif key == "is_active":
            value = bool(value)
        row[key] = value
    return SessionSummaryRow(**row)


class ReviewRequest(BaseModel):
    decision_id: int
    # Deprecated: ignored. The reviewer is always the authenticated caller's username.
    reviewer: Optional[str] = None
    is_correct: bool
    correct_action: Optional[str] = None
    notes: Optional[str] = None


class ReviewResponse(BaseModel):
    success: bool = True
    review_id: int
    decision_id: int
    reviewer: str
    is_correct: bool


class SessionReviewRow(BaseModel):
    decision_id: int
    reviewer: str
    is_correct: bool
    correct_action: Optional[str] = None
    notes: Optional[str] = None
    reviewed_at: Optional[str] = None


class SessionReviewsResponse(BaseModel):
    success: bool = True
    session_id: str
    reviews: List[SessionReviewRow]


class FPFNRatesResponse(BaseModel):
    success: bool = True
    rates: dict


class BiasReportResponse(BaseModel):
    success: bool = True
    total_evaluated: int
    aave_count: int
    sae_count: int
    uncertain_count: int
    aave_flagging_rate: Optional[float]
    sae_flagging_rate: Optional[float]
    flagging_rate_gap: Optional[float]
    flagging_chi2_pvalue: Optional[float]
    aave_fpr: Optional[float]
    sae_fpr: Optional[float]
    fpr_gap: Optional[float]
    is_conclusive: bool
    inconclusiveness_reasons: List[str]
    proxy_limitations: List[str]
    summary_text: str


class BiasAnnotatedRow(BaseModel):
    decision_id: int
    session_id: str
    action: str
    transcript: str
    dialect_score: float
    dialect_label: str


class BiasAnnotatedResponse(BaseModel):
    success: bool = True
    total: int
    rows: List[dict]
