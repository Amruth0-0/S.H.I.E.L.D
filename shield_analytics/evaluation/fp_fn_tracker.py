"""Human-review workflow and false-positive / false-negative rate computation.

Terminology
  True Positive  (TP) — Pipeline flagged content; reviewer confirmed correct.
  False Positive (FP) — Pipeline flagged content; reviewer marked as incorrect
                         (the content was actually benign).
  True Negative  (TN) — Pipeline allowed content; reviewer confirmed correct.
  False Negative (FN) — Pipeline allowed content; reviewer marked as incorrect
                         (the content should have been flagged).

Design
- Maintains a ``decision_reviews`` table in the same database as the decisions
  table so reviews are co-located with the data they annotate.
- Schema is created lazily on first use via SQLAlchemy's ``create_all`` so no
  migration is needed for new installations.
- Computes FP/FN rates from all *reviewed* decisions only; unreviewed
  decisions are excluded from rate calculations.
- Rates are reported with confidence intervals using Wilson score intervals.

Usage
    from shield_analytics.evaluation.fp_fn_tracker import FPFNTracker

    tracker = FPFNTracker(database_url="sqlite:///shield.db")

    # Mark a decision as a false positive
    tracker.mark_review(decision_id=42, reviewer="alice", is_correct=False,
                        correct_action="allow", notes="Speech was sarcastic, not toxic.")

    # Get aggregated rates
    rates = tracker.compute_rates()
    print(rates)
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session as SyncSession

from shield_analytics.actions import normalise_actions

logger = logging.getLogger(__name__)


# ── ORM Base for the reviews table (standalone, does not import backend models) ──

class _ReviewBase(DeclarativeBase):
    pass


class DecisionReview(_ReviewBase):
    """
    A human reviewer's assessment of a single pipeline decision.

    Columns
    ───────
      id               — Auto-increment primary key.
      decision_id      — FK-like reference to decisions.id (not enforced
                         here to allow cross-database setups).
      reviewer         — Username or identifier of the reviewing human.
      is_correct       — True if the pipeline decision was correct.
      correct_action   — What action the reviewer believes should have been
                         taken (populated when is_correct=False).
      notes            — Free-text reviewer notes.
      reviewed_at      — UTC timestamp of the review.
    """

    __tablename__ = "decision_reviews"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    decision_id: int = Column(Integer, nullable=False, index=True)
    reviewer: str = Column(String(64), nullable=False)
    is_correct: bool = Column(Boolean, nullable=False)
    correct_action: Optional[str] = Column(String(32), nullable=True)
    notes: Optional[str] = Column(Text, nullable=True)
    reviewed_at: datetime = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class FPFNTracker:
    """
    Track and compute false-positive and false-negative rates from human reviews.

    Parameters
    ----------
    database_url:
        Synchronous SQLAlchemy URL pointing at the S.H.I.E.L.D. database.
        The ``decision_reviews`` table is created automatically if absent.
    """

    # Actions the pipeline considers "flagging" events (non-allow).
    _FLAGGING_ACTIONS: frozenset[str] = frozenset({"warn", "mute", "mask", "flag"})

    def __init__(self, database_url: str) -> None:
        self._engine = create_engine(database_url, future=True)
        # Create the reviews table if it does not yet exist.
        _ReviewBase.metadata.create_all(self._engine)

    # ── Public API ─────────────────────────────────────────────────────────────

    def mark_review(
        self,
        decision_id: int,
        reviewer: str,
        is_correct: bool,
        correct_action: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> DecisionReview:
        """
        Record a human reviewer's assessment of a pipeline decision.

        Parameters
        ----------
        decision_id:
            Primary key of the ``decisions`` row being reviewed.
        reviewer:
            Username or ID of the human reviewer.
        is_correct:
            True if the pipeline's decision was correct; False if it was wrong.
        correct_action:
            The action the reviewer believes should have been taken.
            Must be provided when ``is_correct=False``.
        notes:
            Optional free-text notes from the reviewer.

        Returns
        -------
        DecisionReview:
            The persisted review row.

        Raises
        ------
        ValueError:
            If ``is_correct=False`` but ``correct_action`` is not provided.
        """
        if not is_correct and correct_action is None:
            raise ValueError(
                "correct_action is required when is_correct=False. "
                "Specify what the pipeline should have done instead."
            )

        review = DecisionReview(
            decision_id=decision_id,
            reviewer=reviewer,
            is_correct=is_correct,
            correct_action=correct_action,
            notes=notes,
        )
        with SyncSession(self._engine) as session:
            session.add(review)
            session.commit()
            session.refresh(review)

        logger.info(
            "FPFNTracker: recorded review for decision_id=%d by '%s' (is_correct=%s).",
            decision_id,
            reviewer,
            is_correct,
        )
        return review

    def get_reviews(self, decision_id: Optional[int] = None) -> pd.DataFrame:
        """
        Load all review rows (optionally filtered to a single decision) into a
        DataFrame.

        Columns
        ───────
          id, decision_id, reviewer, is_correct, correct_action, notes, reviewed_at
        """
        query = "SELECT * FROM decision_reviews"
        params: dict = {}

        if decision_id is not None:
            query += " WHERE decision_id = :decision_id"
            params["decision_id"] = decision_id

        with self._engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)

        if not df.empty:
            df["reviewed_at"] = pd.to_datetime(df["reviewed_at"], utc=True)
        return df

    def get_session_reviews(self, session_id: str) -> list[dict]:
        """
        Latest review of each reviewed decision in one session, oldest decision first.

        Each dict has decision_id, reviewer, is_correct, correct_action, notes
        and reviewed_at (ISO 8601, UTC).
        """
        query = text(
            "SELECT r.decision_id, r.reviewer, r.is_correct, r.correct_action, r.notes, r.reviewed_at "
            "FROM decision_reviews r JOIN decisions d ON d.id = r.decision_id "
            "WHERE d.session_id = :session_id ORDER BY r.decision_id, r.id"
        )
        latest: dict[int, dict] = {}
        with self._engine.connect() as conn:
            for row in conn.execute(query, {"session_id": session_id}).mappings():
                # A raw query on SQLite returns the stored text, not a datetime.
                reviewed_at = pd.to_datetime(row["reviewed_at"], utc=True) if row["reviewed_at"] else None
                latest[row["decision_id"]] = {
                    "decision_id": row["decision_id"],
                    "reviewer": row["reviewer"],
                    "is_correct": bool(row["is_correct"]),
                    "correct_action": row["correct_action"],
                    "notes": row["notes"],
                    "reviewed_at": reviewed_at.isoformat() if reviewed_at is not None else None,
                }
        return list(latest.values())

    def compute_rates(self) -> dict:
        """
        Compute FP/FN rates from all reviewed decisions.

        Algorithm
        ─────────
        For each reviewed decision, join back to the ``decisions`` table to
        retrieve the pipeline's original action.

        Classification
        ──~~~~~~~~~~~~
          - Pipeline took a *flagging* action (warn/mute/mask/flag) AND
            reviewer says is_correct=False  → False Positive.
          - Pipeline took *allow* action AND reviewer says is_correct=False
            → False Negative.
          - Pipeline took a flagging action AND reviewer says is_correct=True
            → True Positive.
          - Pipeline took allow AND reviewer says is_correct=True
            → True Negative.

        Returns
        -------
        dict with keys:
          reviewed_count  — Total number of reviewed decisions.
          tp              — True positive count.
          tn              — True negative count.
          fp              — False positive count.
          fn              — False negative count.
          fpr             — False positive rate: FP / (FP + TN). None if undefined.
          fnr             — False negative rate: FN / (FN + TP). None if undefined.
          precision       — TP / (TP + FP). None if undefined.
          recall          — TP / (TP + FN). None if undefined.
          f1              — Harmonic mean of precision and recall. None if undefined.
          fpr_ci_95       — 95% Wilson confidence interval for FPR as (low, high).
          fnr_ci_95       — 95% Wilson confidence interval for FNR as (low, high).

        Note
        ----
        Rates are computed only from reviewed decisions. Unreviewed decisions
        are intentionally excluded — computing rates from the pipeline's own
        output without ground-truth labels would be circular and misleading.
        """
        reviews_df = self.get_reviews()
        if reviews_df.empty:
            logger.warning(
                "FPFNTracker.compute_rates: no reviews found — returning zero counts."
            )
            return self._empty_rates()

        # Load corresponding pipeline decisions
        decision_ids = reviews_df["decision_id"].tolist()
        placeholders = ", ".join(f":d_{i}" for i in range(len(decision_ids)))
        params = {f"d_{i}": did for i, did in enumerate(decision_ids)}

        with self._engine.connect() as conn:
            decisions_df = pd.read_sql(
                text(
                    f"SELECT id, action FROM decisions WHERE id IN ({placeholders})"
                ),
                conn,
                params=params,
            )
        normalise_actions(decisions_df)

        merged = reviews_df.merge(
            decisions_df.rename(columns={"id": "decision_id", "action": "pipeline_action"}),
            on="decision_id",
            how="inner",
        )

        if merged.empty:
            logger.warning(
                "FPFNTracker.compute_rates: review rows found but no matching "
                "decisions in DB — decision_ids may be stale."
            )
            return self._empty_rates()

        # Classify each reviewed decision
        def _classify(row: pd.Series) -> str:
            pipeline_flagged = row["pipeline_action"] in self._FLAGGING_ACTIONS
            reviewer_says_correct = bool(row["is_correct"])

            if pipeline_flagged and reviewer_says_correct:
                return "TP"
            if pipeline_flagged and not reviewer_says_correct:
                return "FP"
            if not pipeline_flagged and reviewer_says_correct:
                return "TN"
            # not pipeline_flagged and not reviewer_says_correct
            return "FN"

        merged["classification"] = merged.apply(_classify, axis=1)
        counts = merged["classification"].value_counts().to_dict()

        tp = counts.get("TP", 0)
        tn = counts.get("TN", 0)
        fp = counts.get("FP", 0)
        fn = counts.get("FN", 0)
        reviewed_count = len(merged)

        fpr = fp / (fp + tn) if (fp + tn) > 0 else None
        fnr = fn / (fn + tp) if (fn + tp) > 0 else None
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )

        fpr_ci = self._wilson_ci(fp, fp + tn) if (fp + tn) > 0 else None
        fnr_ci = self._wilson_ci(fn, fn + tp) if (fn + tp) > 0 else None

        logger.info(
            "FPFNTracker: rates computed — TP=%d TN=%d FP=%d FN=%d FPR=%.3f FNR=%.3f",
            tp,
            tn,
            fp,
            fn,
            fpr if fpr is not None else float("nan"),
            fnr if fnr is not None else float("nan"),
        )

        return {
            "reviewed_count": reviewed_count,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "fpr": round(fpr, 4) if fpr is not None else None,
            "fnr": round(fnr, 4) if fnr is not None else None,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "fpr_ci_95": tuple(round(v, 4) for v in fpr_ci) if fpr_ci else None,
            "fnr_ci_95": tuple(round(v, 4) for v in fnr_ci) if fnr_ci else None,
        }

    # ── Statistical helpers ────────────────────────────────────────────────────

    @staticmethod
    def _wilson_ci(positives: int, total: int, z: float = 1.96) -> tuple[float, float]:
        """
        Compute a Wilson score confidence interval for a proportion.

        Parameters
        ----------
        positives:
            Number of positive outcomes.
        total:
            Total number of trials.
        z:
            Z-score for the desired confidence level (default 1.96 → 95%).

        Returns
        -------
        (lower, upper) tuple of the confidence interval bounds.
        """
        if total == 0:
            return (0.0, 0.0)
        p_hat = positives / total
        denominator = 1 + z ** 2 / total
        centre = (p_hat + z ** 2 / (2 * total)) / denominator
        margin = (z * math.sqrt(p_hat * (1 - p_hat) / total + z ** 2 / (4 * total ** 2))) / denominator
        return (max(0.0, centre - margin), min(1.0, centre + margin))

    @staticmethod
    def _empty_rates() -> dict:
        """Return a zero-filled rates dict for consistency."""
        return {
            "reviewed_count": 0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "fpr": None,
            "fnr": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "fpr_ci_95": None,
            "fnr_ci_95": None,
        }
