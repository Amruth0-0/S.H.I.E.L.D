"""
Moderation action names as the analytics code counts them.

The decision engine stores ``flag_for_review`` (ASR failed, a human should
check), while every aggregation, chart and FP/FN bucket here uses the short
name ``flag``.  Loaders pass their DataFrames through :func:`normalise_actions`
so those decisions are counted instead of silently dropped.
"""

from __future__ import annotations

import pandas as pd

ACTION_ALIASES: dict[str, str] = {"flag_for_review": "flag"}


def normalise_actions(df: pd.DataFrame, column: str = "action") -> pd.DataFrame:
    """Rename stored action names to their analytics names in ``df[column]`` (in place)."""
    if not df.empty and column in df.columns:
        df[column] = df[column].replace(ACTION_ALIASES)
    return df
