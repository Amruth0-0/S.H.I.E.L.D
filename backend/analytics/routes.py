"""
analytics/routes.py
────────────────────
REST API for the shield_analytics aggregation and evaluation pipeline.

Endpoints
─────────
  GET  /analytics/trends/daily         — Daily action counts (filterable by date range).
  GET  /analytics/trends/weekly        — Weekly action counts.
  GET  /analytics/trends/totals        — Overall action totals with percentages.
  GET  /analytics/sessions/summary     — Per-session summary statistics.
  GET  /analytics/fp-fn/rates          — FP/FN rates from reviewed decisions.
  POST /analytics/fp-fn/reviews        — Submit a human review for a decision.
  GET  /analytics/bias/report          — Dialect-based disparity evaluation report.
  GET  /analytics/bias/annotated       — Decisions annotated with dialect proxy scores.

Design
──────
- All endpoints require JWT authentication (consistent with history/routes.py).
- Authorization (auth/permissions.py):
    trends/*, sessions/summary  → scoped to the caller's own sessions; admins
                                  see everything (optional ?user_id= filter).
    fp-fn/reviews (POST)        → session owner, moderator or admin; the
                                  reviewer is recorded as the caller's username.
    fp-fn/rates, bias/report    → moderator or admin (corpus-wide aggregates).
    bias/annotated              → admin only (exposes raw transcripts).
- Heavy aggregation is performed by shield_analytics modules using synchronous
  SQLAlchemy; run in a thread executor to avoid blocking the FastAPI event loop.
- Response schemas use Pydantic models for type safety and auto-documentation.
- The database URL is resolved from the application settings so the analytics
  layer uses the same database as the rest of the backend.

Note on thread executor usage
─────────────────────────────
shield_analytics uses synchronous SQLAlchemy (create_engine / Session) for
compatibility with pandas read_sql and notebook environments. FastAPI's
``run_in_executor`` executes these calls on a thread-pool worker so the async
event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import math
import sys
from functools import partial
from pathlib import Path
from typing import Any, Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from auth.jwt_handler import get_current_user
from auth.permissions import (
    ROLE_ADMIN,
    ROLE_MODERATOR,
    can_modify_session,
    require_role,
    scoped_user_id,
)
from db import crud
from db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["Analytics"])

# shield_analytics lives at the repository root, next to backend/.
_REPO_ROOT = Path(__file__).resolve().parents[2]


# ── Helper: import shield_analytics ───────────────────────────────────────────

def _ensure_shield_analytics_importable() -> None:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


def _analytics_attr(module: str, name: str) -> Any:
    """
    Import ``shield_analytics.<module>.<name>``.

    The repo root is added to sys.path so the backend works when started from
    backend/ without PYTHONPATH. An import failure becomes a JSON 500 instead
    of an unhandled ModuleNotFoundError.
    """
    _ensure_shield_analytics_importable()
    try:
        return getattr(importlib.import_module(f"shield_analytics.{module}"), name)
    except (ImportError, AttributeError) as exc:
        logger.error("analytics: cannot import shield_analytics.%s.%s: %s", module, name, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analytics unavailable: could not import shield_analytics.{module} ({exc}).",
        )


# ── Helper: resolve synchronous database URL ──────────────────────────────────

def _sync_db_url() -> str:
    """
    Convert the async SQLAlchemy URL to a synchronous equivalent.

    The shield_analytics package uses synchronous SQLAlchemy; the FastAPI
    backend uses async. We swap only the driver name (sqlite+aiosqlite →
    sqlite, postgresql+asyncpg → postgresql) so the database path is kept
    verbatim — relative sqlite paths stay relative.
    """
    url = make_url(settings.async_database_url)
    sync_driver = {"sqlite+aiosqlite": "sqlite", "postgresql+asyncpg": "postgresql"}.get(url.drivername)
    if sync_driver is not None:
        url = url.set(drivername=sync_driver)
    return url.render_as_string(hide_password=False)


async def _run_sync(func, *args, **kwargs):
    """Run a blocking function in the default thread executor."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))


# ── Response schemas ───────────────────────────────────────────────────────────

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


# ── Trend endpoints ────────────────────────────────────────────────────────────

@router.get(
    "/trends/daily",
    response_model=TrendResponse,
    summary="Daily action counts",
    description=(
        "Return per-day decision counts broken down by action type "
        "(allow / warn / mute / mask / flag). Optionally filter by date range."
    ),
)
async def daily_trends(
    since: Optional[str] = Query(None, description="ISO date lower bound (YYYY-MM-DD)."),
    until: Optional[str] = Query(None, description="ISO date upper bound (YYYY-MM-DD)."),
    user_id: Optional[int] = Query(None, description="Admin only: filter by user ID."),
    current_user: dict = Depends(get_current_user),
) -> TrendResponse:
    """Return daily decision counts by action type."""
    TrendAggregator = _analytics_attr("aggregation.trend_aggregator", "TrendAggregator")

    owner_filter = scoped_user_id(current_user, user_id)

    def _compute():
        aggregator = TrendAggregator(_sync_db_url())
        return aggregator.daily_action_counts(since=since, until=until, user_id=owner_filter)

    try:
        df = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/trends/daily: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute daily trends.",
        )

    return TrendResponse(
        since=since,
        until=until,
        rows=df.to_dict(orient="records"),
    )


@router.get(
    "/trends/weekly",
    response_model=TrendResponse,
    summary="Weekly action counts",
    description=(
        "Return per-week decision counts broken down by action type. "
        "Week starts on Monday. Optionally filter by date range."
    ),
)
async def weekly_trends(
    since: Optional[str] = Query(None, description="ISO date lower bound (YYYY-MM-DD)."),
    until: Optional[str] = Query(None, description="ISO date upper bound (YYYY-MM-DD)."),
    user_id: Optional[int] = Query(None, description="Admin only: filter by user ID."),
    current_user: dict = Depends(get_current_user),
) -> TrendResponse:
    """Return weekly decision counts by action type."""
    TrendAggregator = _analytics_attr("aggregation.trend_aggregator", "TrendAggregator")

    owner_filter = scoped_user_id(current_user, user_id)

    def _compute():
        aggregator = TrendAggregator(_sync_db_url())
        return aggregator.weekly_action_counts(since=since, until=until, user_id=owner_filter)

    try:
        df = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/trends/weekly: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute weekly trends.",
        )

    return TrendResponse(
        since=since,
        until=until,
        rows=df.to_dict(orient="records"),
    )


@router.get(
    "/trends/totals",
    response_model=ActionTotalsResponse,
    summary="Overall action distribution",
    description=(
        "Return total decision counts per action type with percentage shares. "
        "Useful for pie charts and summary tables."
    ),
)
async def action_totals(
    since: Optional[str] = Query(None),
    until: Optional[str] = Query(None),
    user_id: Optional[int] = Query(None, description="Admin only: filter by user ID."),
    current_user: dict = Depends(get_current_user),
) -> ActionTotalsResponse:
    """Return aggregate action counts with percentage distribution."""
    TrendAggregator = _analytics_attr("aggregation.trend_aggregator", "TrendAggregator")

    owner_filter = scoped_user_id(current_user, user_id)

    def _compute():
        aggregator = TrendAggregator(_sync_db_url())
        return aggregator.action_totals(since=since, until=until, user_id=owner_filter)

    try:
        df = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/trends/totals: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute action totals.",
        )

    return ActionTotalsResponse(totals=df.to_dict(orient="records"))


# ── Session summary endpoint ───────────────────────────────────────────────────

@router.get(
    "/sessions/summary",
    response_model=SessionSummaryResponse,
    summary="Per-session summary statistics",
    description=(
        "Return aggregate statistics for each moderation session: "
        "average emotion score, toxicity score, fusion score, and "
        "action distribution."
    ),
)
async def session_summary(
    user_id: Optional[int] = Query(None, description="Admin only: filter by user ID."),
    include_active: bool = Query(True, description="Include active (live) sessions."),
    current_user: dict = Depends(get_current_user),
) -> SessionSummaryResponse:
    """Return per-session summary statistics."""
    SessionSummaryAggregator = _analytics_attr("aggregation.session_summary", "SessionSummaryAggregator")

    user_id = scoped_user_id(current_user, user_id)

    def _compute():
        aggregator = SessionSummaryAggregator(_sync_db_url())
        return aggregator.summarize_all_sessions(
            user_id=user_id, include_active=include_active
        )

    try:
        df = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/sessions/summary: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute session summary.",
        )

    rows = [_summary_row(record) for record in df.to_dict(orient="records")]
    return SessionSummaryResponse(total_sessions=len(rows), rows=rows)


# ── FP/FN review endpoints ─────────────────────────────────────────────────────

@router.post(
    "/fp-fn/reviews",
    response_model=ReviewResponse,
    summary="Submit a human review for a pipeline decision",
    description=(
        "Record a human reviewer's assessment of a moderation decision. "
        "Set is_correct=False and provide correct_action when the pipeline made an error."
    ),
    status_code=status.HTTP_201_CREATED,
)
async def submit_review(
    body: ReviewRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> ReviewResponse:
    """Record a human review for a pipeline decision."""
    FPFNTracker = _analytics_attr("evaluation.fp_fn_tracker", "FPFNTracker")

    decision = await crud.get_decision_by_id(db, body.decision_id)
    session = await crud.get_session_record(db, decision.session_id) if decision else None
    if session is None or not can_modify_session(current_user, session.user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Decision {body.decision_id} not found.",
        )
    reviewer = str(current_user.get("username") or current_user.get("sub"))

    def _mark():
        tracker = FPFNTracker(_sync_db_url())
        return tracker.mark_review(
            decision_id=body.decision_id,
            reviewer=reviewer,
            is_correct=body.is_correct,
            correct_action=body.correct_action,
            notes=body.notes,
        )

    try:
        review = await _run_sync(_mark)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error("analytics/fp-fn/reviews: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save review.",
        )

    return ReviewResponse(
        review_id=review.id,
        decision_id=review.decision_id,
        reviewer=review.reviewer,
        is_correct=review.is_correct,
    )


@router.get(
    "/fp-fn/rates",
    response_model=FPFNRatesResponse,
    summary="FP/FN rates from reviewed decisions",
    description=(
        "Compute false-positive and false-negative rates from all human-reviewed "
        "decisions. Rates include 95% Wilson confidence intervals. "
        "Returns zero counts if no decisions have been reviewed yet."
    ),
)
async def fp_fn_rates(
    current_user: dict = Depends(require_role(ROLE_MODERATOR, ROLE_ADMIN)),
) -> FPFNRatesResponse:
    """Return FP/FN rates computed from reviewed decisions."""
    FPFNTracker = _analytics_attr("evaluation.fp_fn_tracker", "FPFNTracker")

    def _compute():
        tracker = FPFNTracker(_sync_db_url())
        return tracker.compute_rates()

    try:
        rates = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/fp-fn/rates: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute FP/FN rates.",
        )

    return FPFNRatesResponse(rates=rates)


# ── Bias / fairness endpoints ─────────────────────────────────────────────────

@router.get(
    "/bias/report",
    response_model=BiasReportResponse,
    summary="Dialect-based disparity evaluation report",
    description=(
        "Run the dialect-based bias evaluation. Partitions transcripts into "
        "AAVE / SAE groups using a proxy classifier and computes flagging-rate "
        "and FPR disparity. All metrics are dialect-based, not demographic."
    ),
)
async def bias_report(
    since: Optional[str] = Query(None),
    until: Optional[str] = Query(None),
    current_user: dict = Depends(require_role(ROLE_MODERATOR, ROLE_ADMIN)),
) -> BiasReportResponse:
    """Return dialect-based disparity metrics."""
    BiasEvaluator = _analytics_attr("evaluation.bias_evaluation", "BiasEvaluator")

    def _compute():
        evaluator = BiasEvaluator(_sync_db_url())
        return evaluator.evaluate_dialect_disparity(since=since, until=until)

    try:
        br = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/bias/report: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute bias report.",
        )

    return BiasReportResponse(
        total_evaluated=br.total_evaluated,
        aave_count=br.aave_count,
        sae_count=br.sae_count,
        uncertain_count=br.uncertain_count,
        aave_flagging_rate=br.aave_flagging_rate,
        sae_flagging_rate=br.sae_flagging_rate,
        flagging_rate_gap=br.flagging_rate_gap,
        flagging_chi2_pvalue=br.flagging_chi2_pvalue,
        aave_fpr=br.aave_fpr,
        sae_fpr=br.sae_fpr,
        fpr_gap=br.fpr_gap,
        is_conclusive=br.is_conclusive,
        inconclusiveness_reasons=br.inconclusiveness_reasons,
        proxy_limitations=br.proxy_limitations,
        summary_text=br.summary_text(),
    )


@router.get(
    "/bias/annotated",
    response_model=BiasAnnotatedResponse,
    summary="Decisions annotated with dialect proxy scores",
    description=(
        "Return pipeline decisions enriched with the dialect proxy's score "
        "and label (AAVE / SAE / UNCERTAIN). Useful for manual inspection and "
        "the bias_analysis.ipynb notebook."
    ),
)
async def bias_annotated(
    since: Optional[str] = Query(None),
    until: Optional[str] = Query(None),
    limit: int = Query(200, ge=1, le=1000),
    current_user: dict = Depends(require_role(ROLE_ADMIN)),
) -> BiasAnnotatedResponse:
    """Return dialect-annotated decisions."""
    BiasEvaluator = _analytics_attr("evaluation.bias_evaluation", "BiasEvaluator")

    def _compute():
        evaluator = BiasEvaluator(_sync_db_url())
        df = evaluator.annotated_decisions_df(since=since, until=until)
        return df.head(limit)

    try:
        df = await _run_sync(_compute)
    except Exception as exc:
        logger.error("analytics/bias/annotated: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute annotated decisions.",
        )

    records = df.to_dict(orient="records")
    for row in records:
        for k, v in row.items():
            if hasattr(v, "isoformat"):
                row[k] = v.isoformat()

    return BiasAnnotatedResponse(total=len(records), rows=records)
