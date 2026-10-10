"""
shield_analytics/aggregation/trend_aggregator.py
─────────────────────────────────────────────────
Aggregate moderation decisions over time, producing daily and weekly action
counts and trends.

Design
──────
- Reads the `decisions` table via a synchronous SQLAlchemy connection so that
  this module stays independent of the FastAPI async runtime and can be driven
  from notebooks, CLI scripts, or the reporting pipeline.
- Uses pandas groupby for efficient in-process aggregation.
- A simple dict cache stores the last precomputed rollup keyed by (granularity,
  since) so repeated dashboard loads do not re-scan the full table.
- The cache can be invalidated explicitly or by providing ``force_refresh=True``.

Usage
─────
    from shield_analytics.aggregation.trend_aggregator import TrendAggregator

    aggregator = TrendAggregator(database_url="sqlite:///shield.db")
    daily_df   = aggregator.daily_action_counts(since="2024-01-01")
    weekly_df  = aggregator.weekly_action_counts()
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text

from shield_analytics.actions import normalise_actions

logger = logging.getLogger(__name__)

# Valid action types produced by the decision engine.
KNOWN_ACTIONS: list[str] = ["allow", "warn", "mute", "mask", "flag"]


class TrendAggregator:
    """
    Aggregate moderation decisions over time into trend data.

    Parameters
    ----------
    database_url:
        Synchronous SQLAlchemy URL pointing at the S.H.I.E.L.D. database.
        Example: ``"sqlite:///backend/shield.db"``
    """

    def __init__(self, database_url: str) -> None:
        self._engine = create_engine(database_url, future=True)
        self._cache: dict[tuple, pd.DataFrame] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def daily_action_counts(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
        force_refresh: bool = False,
        user_id: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Return a DataFrame of daily decision counts broken down by action type.

        Columns
        ───────
          date      — Calendar date (YYYY-MM-DD).
          action    — Moderation action (allow / warn / mute / mask / flag).
          count     — Number of decisions with that action on that date.

        Parameters
        ----------
        since:
            ISO date string (YYYY-MM-DD) filtering decisions on or after this date.
        until:
            ISO date string (YYYY-MM-DD) filtering decisions up to and including
            this date.
        force_refresh:
            Bypass the in-process cache and re-query the database.
        user_id:
            When given, only count decisions from sessions owned by this user.
        """
        cache_key = ("daily", since, until, user_id)
        if not force_refresh and cache_key in self._cache:
            logger.debug("TrendAggregator: returning cached daily counts.")
            return self._cache[cache_key]

        raw_df = self._load_decisions(since=since, until=until, user_id=user_id)
        if raw_df.empty:
            result = self._empty_trend_dataframe()
            self._cache[cache_key] = result
            return result

        raw_df["date"] = raw_df["created_at"].dt.date.astype(str)
        daily = (
            raw_df.groupby(["date", "action"])
            .size()
            .reset_index(name="count")
            .sort_values(["date", "action"])
        )
        result = self._fill_missing_actions(daily, freq="date")
        self._cache[cache_key] = result
        logger.info(
            "TrendAggregator: computed daily counts (%d rows, since=%s, until=%s).",
            len(result),
            since,
            until,
        )
        return result

    def weekly_action_counts(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
        force_refresh: bool = False,
        user_id: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Return a DataFrame of weekly decision counts broken down by action type.

        Columns
        ───────
          week_start — ISO date of the Monday that begins the week.
          action     — Moderation action.
          count      — Number of decisions with that action in that week.

        Parameters
        ----------
        since:
            ISO date string (YYYY-MM-DD) for lower bound filtering.
        until:
            ISO date string (YYYY-MM-DD) for upper bound filtering.
        force_refresh:
            Bypass the in-process cache.
        user_id:
            When given, only count decisions from sessions owned by this user.
        """
        cache_key = ("weekly", since, until, user_id)
        if not force_refresh and cache_key in self._cache:
            logger.debug("TrendAggregator: returning cached weekly counts.")
            return self._cache[cache_key]

        raw_df = self._load_decisions(since=since, until=until, user_id=user_id)
        if raw_df.empty:
            result = self._empty_trend_dataframe(date_col="week_start")
            self._cache[cache_key] = result
            return result

        raw_df["week_start"] = (
            raw_df["created_at"]
            .dt.to_period("W")
            .dt.start_time.dt.date.astype(str)
        )
        weekly = (
            raw_df.groupby(["week_start", "action"])
            .size()
            .reset_index(name="count")
            .sort_values(["week_start", "action"])
        )
        result = self._fill_missing_actions(weekly, freq="week_start")
        self._cache[cache_key] = result
        logger.info(
            "TrendAggregator: computed weekly counts (%d rows, since=%s, until=%s).",
            len(result),
            since,
            until,
        )
        return result

    def action_totals(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Return total decision counts per action type across the entire date range.

        Columns
        ───────
          action — Moderation action label.
          count  — Total number of decisions.
          pct    — Percentage share of total decisions.
        """
        raw_df = self._load_decisions(since=since, until=until, user_id=user_id)
        if raw_df.empty:
            return pd.DataFrame(columns=["action", "count", "pct"])

        totals = (
            raw_df.groupby("action")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        total_decisions = totals["count"].sum()
        totals["pct"] = (totals["count"] / total_decisions * 100).round(2)
        return totals

    def invalidate_cache(self) -> None:
        """Clear the precomputed rollup cache."""
        self._cache.clear()
        logger.info("TrendAggregator: cache invalidated.")

    # ── Private helpers ────────────────────────────────────────────────────────

    def _load_decisions(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Query the decisions table and return a DataFrame with required columns.

        Only columns needed for aggregation are fetched (avoids transferring
        transcript / reason blobs on every analytics query).
        """
        query = "SELECT session_id, action, created_at FROM decisions WHERE 1=1"
        params: dict = {}

        if user_id is not None:
            query += " AND session_id IN (SELECT session_id FROM sessions WHERE user_id = :user_id)"
            params["user_id"] = user_id

        if since:
            query += " AND created_at >= :since"
            params["since"] = since
        if until:
            query += " AND created_at <= :until"
            params["until"] = until

        with self._engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)

        if df.empty:
            return df

        df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
        return normalise_actions(df)

    @staticmethod
    def _empty_trend_dataframe(date_col: str = "date") -> pd.DataFrame:
        """Return an empty DataFrame matching the expected trend schema."""
        return pd.DataFrame(columns=[date_col, "action", "count"])

    @staticmethod
    def _fill_missing_actions(df: pd.DataFrame, freq: str) -> pd.DataFrame:
        """
        Ensure every (date, action) combination appears in the result, filling
        missing combinations with count=0 so charts never have gaps.
        """
        if df.empty:
            return df

        date_col = freq  # the column is named after the frequency key
        all_dates = df[date_col].unique()
        all_actions = KNOWN_ACTIONS

        full_index = pd.MultiIndex.from_product(
            [all_dates, all_actions], names=[date_col, "action"]
        )
        full_df = (
            df.set_index([date_col, "action"])
            .reindex(full_index, fill_value=0)
            .reset_index()
        )
        full_df["count"] = full_df["count"].astype(int)
        return full_df.sort_values([date_col, "action"])
