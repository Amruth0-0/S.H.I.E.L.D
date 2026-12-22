"""REST API for the shield_analytics aggregation and evaluation code.

Trends and summaries are scoped to the caller (admins see all); rates and bias
reports need moderator or admin, and annotated transcripts need admin. A session's
reviews (GET fp-fn/reviews) are readable by whoever may read the session.

shield_analytics uses synchronous SQLAlchemy for pandas and notebooks, so its calls
run in a thread executor to keep the event loop free.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.jwt_handler import get_current_user
from auth.permissions import (
    ROLE_ADMIN,
    ROLE_MODERATOR,
    can_modify_session,
    can_read_session,
    require_role,
    scoped_user_id,
)
from models import crud
from models.session import get_db
from services.analytics_bridge import _analytics_attr, _run_sync, _sync_db_url

from views.analytics import (
    TrendResponse,
    ActionTotalsResponse,
    SessionSummaryResponse,
    _summary_row,
    ReviewRequest,
    ReviewResponse,
    SessionReviewRow,
    SessionReviewsResponse,
    FPFNRatesResponse,
    BiasReportResponse,
    BiasAnnotatedResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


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
    "/fp-fn/reviews",
    response_model=SessionReviewsResponse,
    summary="Reviews of one session's decisions",
    description=(
        "Return the latest human review of each reviewed decision in a session, "
        "so a review queue can show what is already done. Readable by whoever "
        "may read the session's decisions (owner or admin); otherwise 404."
    ),
)
async def list_session_reviews(
    session_id: str = Query(..., description="Session whose decisions' reviews to return."),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> SessionReviewsResponse:
    """Return the latest review per decision for one session."""
    session = await crud.get_session_record(db, session_id)
    if session is None or not can_read_session(current_user, session.user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    FPFNTracker = _analytics_attr("evaluation.fp_fn_tracker", "FPFNTracker")

    def _load():
        return FPFNTracker(_sync_db_url()).get_session_reviews(session_id)

    try:
        rows = await _run_sync(_load)
    except Exception as exc:
        logger.error("analytics/fp-fn/reviews (GET): %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load reviews.",
        )

    return SessionReviewsResponse(
        session_id=session_id,
        reviews=[SessionReviewRow(**row) for row in rows],
    )


@router.get(
    "/fp-fn/rates",
    response_model=FPFNRatesResponse,
    summary="FP/FN rates from reviewed decisions",
    description=(
        "Compare the pipeline and latest human verdict per reviewed decision on "
        "whether to flag or allow the content. Rates include 95% Wilson confidence "
        "intervals. Returns zero counts if no usable verdicts exist."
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
