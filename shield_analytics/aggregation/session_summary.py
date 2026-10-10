"""
shield_analytics/aggregation/session_summary.py
────────────────────────────────────────────────
Per-session summary statistics: average emotion score, average toxicity score,
and action distribution.

Design
──────
- Produces one summary row per session, suitable for tabular display in the
  analytics dashboard or inclusion in a research paper's results section.
- Reads both the `sessions` and `decisions` tables; joined on session_id.
- Empty sessions (no decisions) are included with NaN scores so callers can
  choose whether to drop or display them.

Usage
─────
    from shield_analytics.aggregation.session_summary import SessionSummaryAggregator

    summarizer = SessionSummaryAggregator(database_url="sqlite:///shield.db")
    summary_df = summarizer.summarize_all_sessions()
    by_session  = summarizer.summarize_session("sess_abc123")
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text

from shield_analytics.actions import normalise_actions

logger = logging.getLogger(__name__)


class SessionSummaryAggregator:
    """
    Compute per-session summary statistics from the moderation history.

    Parameters
    ----------
    database_url:
        Synchronous SQLAlchemy URL pointing at the S.H.I.E.L.D. database.
    """

    def __init__(self, database_url: str) -> None:
        self._engine = create_engine(database_url, future=True)

    # ── Public API ─────────────────────────────────────────────────────────────

    def summarize_all_sessions(
        self,
        user_id: Optional[int] = None,
        include_active: bool = True,
    ) -> pd.DataFrame:
        """
        Return a summary DataFrame with one row per session.

        Columns
        ───────
          session_id           — Session identifier.
          user_id              — Owning user (nullable).
          created_at           — Session creation timestamp (UTC).
          ended_at             — Session end timestamp (UTC, nullable).
          is_active            — Whether the session is still live.
          total_decisions      — Total number of pipeline decisions.
          avg_emotion_conf     — Mean emotion_confidence across all decisions.
          avg_toxicity_conf    — Mean toxicity_confidence across all decisions.
          avg_fusion_score     — Mean fusion score across all decisions.
          action_allow         — Count of allow decisions.
          action_warn          — Count of warn decisions.
          action_mute          — Count of mute decisions.
          action_mask          — Count of mask decisions.
          action_flag          — Count of flag decisions.
          dominant_action      — Most frequent action for the session.

        Parameters
        ----------
        user_id:
            When provided, restricts results to sessions owned by that user.
        include_active:
            When False, only closed (is_active=False) sessions are included.
        """
        sessions_df = self._load_sessions(user_id=user_id, include_active=include_active)
        if sessions_df.empty:
            return self._empty_summary_dataframe()

        decisions_df = self._load_decisions(session_ids=list(sessions_df["session_id"]))

        if decisions_df.empty:
            # Return session rows with zero/NaN decision stats
            sessions_df["total_decisions"] = 0
            sessions_df["avg_emotion_conf"] = float("nan")
            sessions_df["avg_toxicity_conf"] = float("nan")
            sessions_df["avg_fusion_score"] = float("nan")
            for action in ["allow", "warn", "mute", "mask", "flag"]:
                sessions_df[f"action_{action}"] = 0
            sessions_df["dominant_action"] = None
            return sessions_df

        decision_stats = self._compute_decision_stats(decisions_df)
        result = sessions_df.merge(decision_stats, on="session_id", how="left")
        logger.info(
            "SessionSummaryAggregator: summarized %d sessions.", len(result)
        )
        return result

    def summarize_session(self, session_id: str) -> Optional[pd.Series]:
        """
        Return a single-row Series with summary stats for one session.

        Returns None if the session does not exist.
        """
        df = self.summarize_all_sessions()
        mask = df["session_id"] == session_id
        if not mask.any():
            logger.warning(
                "SessionSummaryAggregator: session '%s' not found.", session_id
            )
            return None
        return df.loc[mask].iloc[0]

    # ── Private helpers ────────────────────────────────────────────────────────

    def _load_sessions(
        self,
        user_id: Optional[int] = None,
        include_active: bool = True,
    ) -> pd.DataFrame:
        """Load session rows from the database."""
        query = (
            "SELECT session_id, user_id, created_at, ended_at, is_active "
            "FROM sessions WHERE 1=1"
        )
        params: dict = {}

        if user_id is not None:
            query += " AND user_id = :user_id"
            params["user_id"] = user_id
        if not include_active:
            query += " AND is_active = 0"

        with self._engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)

        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
            df["ended_at"] = pd.to_datetime(df["ended_at"], utc=True, errors="coerce")
        return df

    def _load_decisions(self, session_ids: list[str]) -> pd.DataFrame:
        """
        Load decision columns needed for summary stats for the given sessions.

        Fetches only the columns needed to avoid transferring large text blobs.
        """
        if not session_ids:
            return pd.DataFrame()

        # Build a parameterised IN clause
        placeholders = ", ".join(f":sid_{i}" for i in range(len(session_ids)))
        query = (
            f"SELECT session_id, action, emotion_confidence, toxicity_confidence, "
            f"fusion_score FROM decisions WHERE session_id IN ({placeholders})"
        )
        params = {f"sid_{i}": sid for i, sid in enumerate(session_ids)}

        with self._engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)

        return normalise_actions(df)

    @staticmethod
    def _compute_decision_stats(decisions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate decision rows into per-session summary stats.

        Returns a DataFrame with one row per session_id.
        """
        # Numeric averages
        numeric_stats = decisions_df.groupby("session_id").agg(
            total_decisions=("action", "count"),
            avg_emotion_conf=("emotion_confidence", "mean"),
            avg_toxicity_conf=("toxicity_confidence", "mean"),
            avg_fusion_score=("fusion_score", "mean"),
        ).reset_index()

        # Per-action counts via pivot
        action_counts = (
            decisions_df.groupby(["session_id", "action"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        # Ensure all known action columns exist and have consistent int dtype.
        # The unstack + rename pipeline can leave columns as object dtype when
        # there are mixed fill_value types; cast explicitly so idxmax() works.
        for action in ["allow", "warn", "mute", "mask", "flag"]:
            raw_col = action
            renamed_col = f"action_{action}"
            if raw_col in action_counts.columns:
                action_counts = action_counts.rename(columns={raw_col: renamed_col})
            if renamed_col not in action_counts.columns:
                action_counts[renamed_col] = 0
            action_counts[renamed_col] = action_counts[renamed_col].astype(int)

        # Dominant action per session
        action_cols = [f"action_{a}" for a in ["allow", "warn", "mute", "mask", "flag"]]
        existing_action_cols = [c for c in action_cols if c in action_counts.columns]

        def _dominant(row: pd.Series) -> Optional[str]:
            sub = row[existing_action_cols].astype(int)
            if sub.sum() == 0:
                return None
            return str(sub.idxmax()).replace("action_", "")

        action_counts["dominant_action"] = action_counts.apply(_dominant, axis=1)

        # Merge numeric stats with action counts
        result = numeric_stats.merge(action_counts[["session_id"] + existing_action_cols + ["dominant_action"]], on="session_id", how="left")
        return result

    @staticmethod
    def _empty_summary_dataframe() -> pd.DataFrame:
        """Return an empty DataFrame matching the expected summary schema."""
        return pd.DataFrame(
            columns=[
                "session_id", "user_id", "created_at", "ended_at", "is_active",
                "total_decisions", "avg_emotion_conf", "avg_toxicity_conf",
                "avg_fusion_score",
                "action_allow", "action_warn", "action_mute", "action_mask", "action_flag",
                "dominant_action",
            ]
        )
