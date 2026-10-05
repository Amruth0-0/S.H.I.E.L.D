"""
shield_analytics/reporting/report_generator.py
───────────────────────────────────────────────
Assemble all analytics sub-modules into a unified report structure.

The ReportGenerator is the primary entry point for producing complete analytics
reports that can be exported for the research paper and/or embedded in the
dashboard API.

Design
──────
- Composes TrendAggregator, SessionSummaryAggregator, FPFNTracker, and
  BiasEvaluator into a single report object.
- Each section can be generated independently or as part of a full report run.
- Produces both in-memory DataFrames (for downstream export) and a Matplotlib
  Figure grid (for visual inspection and PNG/SVG export).
- Does not write files itself — delegates to ReportExporter.

Usage
─────
    from shield_analytics.reporting.report_generator import ReportGenerator

    generator = ReportGenerator(database_url="sqlite:///shield.db")
    report = generator.build_full_report()

    # Access sections
    report.trend_daily_df
    report.session_summary_df
    report.fp_fn_rates
    report.bias_report

    # Render plots
    fig = report.render_figures()
    fig.savefig("report_figures.png", dpi=150)

    # Export
    from shield_analytics.reporting.export import ReportExporter
    exporter = ReportExporter(output_dir="./analytics_output")
    exporter.export(report)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from shield_analytics.aggregation.trend_aggregator import TrendAggregator
from shield_analytics.aggregation.session_summary import SessionSummaryAggregator
from shield_analytics.evaluation.fp_fn_tracker import FPFNTracker
from shield_analytics.evaluation.bias_evaluation import BiasEvaluator, DialectDisparityReport

logger = logging.getLogger(__name__)


# ── Report dataclass ───────────────────────────────────────────────────────────

@dataclass
class AnalyticsReport:
    """
    Structured container holding all sections of the analytics report.

    Attributes
    ──────────
      generated_at         — UTC timestamp when the report was assembled.
      since                — Date range lower bound (if filtered).
      until                — Date range upper bound (if filtered).

      trend_daily_df       — Daily action counts (from TrendAggregator).
      trend_weekly_df      — Weekly action counts (from TrendAggregator).
      action_totals_df     — Overall action totals with percentages.

      session_summary_df   — Per-session summary statistics.

      fp_fn_rates          — FP/FN metrics dict (from FPFNTracker).
      reviews_df           — Human review rows used in FP/FN calculation.

      bias_report          — DialectDisparityReport (from BiasEvaluator).
      annotated_df         — Decisions with dialect proxy annotations.
    """

    generated_at: str = ""
    since: Optional[str] = None
    until: Optional[str] = None

    trend_daily_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    trend_weekly_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    action_totals_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    session_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    fp_fn_rates: dict = field(default_factory=dict)
    reviews_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    bias_report: Optional[DialectDisparityReport] = None
    annotated_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    def render_figures(self):
        """
        Render all report plots as a multi-panel Matplotlib Figure.

        Returns
        ───────
        matplotlib.figure.Figure — the assembled figure, ready for saving.

        Panels
        ──────
          1. Daily action counts (stacked bar chart).
          2. Weekly action counts (stacked bar chart).
          3. Action totals pie chart.
          4. Session decision count distribution (histogram).
          5. FP/FN confusion matrix heatmap.
          6. Dialect-based flagging rate comparison (bar chart).
        """
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend for script/notebook use
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(18, 20))
        fig.suptitle("S.H.I.E.L.D. Moderation Analytics Report", fontsize=16, y=0.98)

        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

        # Panel 1: Daily action counts
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_action_trend(ax1, self.trend_daily_df, date_col="date",
                                title="Daily Action Counts")

        # Panel 2: Weekly action counts
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_action_trend(ax2, self.trend_weekly_df, date_col="week_start",
                                title="Weekly Action Counts")

        # Panel 3: Action totals pie
        ax3 = fig.add_subplot(gs[1, 0])
        self._plot_action_pie(ax3, self.action_totals_df)

        # Panel 4: Session decision distribution
        ax4 = fig.add_subplot(gs[1, 1])
        self._plot_session_distribution(ax4, self.session_summary_df)

        # Panel 5: FP/FN confusion heatmap
        ax5 = fig.add_subplot(gs[2, 0])
        self._plot_confusion_heatmap(ax5, self.fp_fn_rates)

        # Panel 6: Dialect-based flagging rate comparison
        ax6 = fig.add_subplot(gs[2, 1])
        self._plot_dialect_disparity(ax6, self.bias_report)

        return fig

    # ── Plot helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _plot_action_trend(ax, df: pd.DataFrame, date_col: str, title: str) -> None:
        """Plot a stacked bar chart of action counts over time."""
        import matplotlib.pyplot as plt

        ax.set_title(title, fontsize=11)
        ax.set_xlabel(date_col.replace("_", " ").title())
        ax.set_ylabel("Decision Count")

        if df.empty or date_col not in df.columns:
            ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                    transform=ax.transAxes)
            return

        pivot = df.pivot_table(index=date_col, columns="action", values="count",
                               aggfunc="sum", fill_value=0)
        action_colours = {
            "allow": "#4CAF50",
            "warn": "#FF9800",
            "mute": "#F44336",
            "mask": "#9C27B0",
            "flag": "#2196F3",
        }
        colours = [action_colours.get(c, "#888888") for c in pivot.columns]
        pivot.plot(kind="bar", stacked=True, ax=ax, color=colours, width=0.8)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.legend(fontsize=7, loc="upper right")

    @staticmethod
    def _plot_action_pie(ax, df: pd.DataFrame) -> None:
        """Plot a pie chart of total action distribution."""
        ax.set_title("Overall Action Distribution", fontsize=11)

        if df.empty or "action" not in df.columns:
            ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                    transform=ax.transAxes)
            return

        colours_map = {
            "allow": "#4CAF50",
            "warn": "#FF9800",
            "mute": "#F44336",
            "mask": "#9C27B0",
            "flag": "#2196F3",
        }
        colours = [colours_map.get(a, "#888888") for a in df["action"]]
        ax.pie(
            df["count"],
            labels=df["action"],
            autopct="%1.1f%%",
            colors=colours,
            startangle=140,
        )

    @staticmethod
    def _plot_session_distribution(ax, df: pd.DataFrame) -> None:
        """Plot a histogram of decisions per session."""
        ax.set_title("Decisions per Session (Distribution)", fontsize=11)
        ax.set_xlabel("Number of Decisions")
        ax.set_ylabel("Session Count")

        if df.empty or "total_decisions" not in df.columns:
            ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                    transform=ax.transAxes)
            return

        ax.hist(df["total_decisions"].dropna(), bins=20, color="#5C6BC0", edgecolor="white")

    @staticmethod
    def _plot_confusion_heatmap(ax, rates: dict) -> None:
        """Plot a 2x2 confusion matrix heatmap from FP/FN rates."""
        import numpy as np

        ax.set_title("Review-Based Confusion Matrix", fontsize=11)

        if not rates or rates.get("reviewed_count", 0) == 0:
            ax.text(0.5, 0.5, "No reviewed decisions", ha="center", va="center",
                    transform=ax.transAxes)
            return

        matrix = [
            [rates.get("tp", 0), rates.get("fp", 0)],
            [rates.get("fn", 0), rates.get("tn", 0)],
        ]
        matrix_arr = [[float(x) for x in row] for row in matrix]

        im = ax.imshow(matrix_arr, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted Flagged", "Predicted Allow"])
        ax.set_yticklabels(["Actual Flagged", "Actual Allow"])

        labels = [["TP", "FP"], ["FN", "TN"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{labels[i][j]}\n{matrix[i][j]}",
                        ha="center", va="center", fontsize=10,
                        color="white" if matrix_arr[i][j] > max(
                            v for row in matrix_arr for v in row) / 2 else "black")

    @staticmethod
    def _plot_dialect_disparity(ax, bias_report: Optional[DialectDisparityReport]) -> None:
        """Plot a side-by-side bar chart of dialect-based flagging rates."""
        ax.set_title("Dialect-Based Flagging Rate\n(proxy-classified, not demographic)", fontsize=10)
        ax.set_ylabel("Flagging Rate")

        if (
            bias_report is None
            or bias_report.aave_flagging_rate is None
            or bias_report.sae_flagging_rate is None
        ):
            ax.text(0.5, 0.5, "Insufficient data\n(see bias report for details)",
                    ha="center", va="center", transform=ax.transAxes)
            return

        groups = ["AAVE\n(proxy)", "SAE\n(proxy)"]
        rates = [bias_report.aave_flagging_rate, bias_report.sae_flagging_rate]
        colours = ["#EF5350", "#42A5F5"]
        bars = ax.bar(groups, rates, color=colours, width=0.4)
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{rate:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.axhline(y=rates[1], linestyle="--", color="gray", alpha=0.5, linewidth=0.8)


# ── Report generator ───────────────────────────────────────────────────────────

class ReportGenerator:
    """
    Assemble a complete analytics report from all sub-modules.

    Parameters
    ----------
    database_url:
        Synchronous SQLAlchemy URL pointing at the S.H.I.E.L.D. database.
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self._trend = TrendAggregator(database_url)
        self._session_summary = SessionSummaryAggregator(database_url)
        self._fp_fn = FPFNTracker(database_url)
        self._bias = BiasEvaluator(database_url)

    def build_full_report(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> AnalyticsReport:
        """
        Build a complete analytics report.

        Parameters
        ----------
        since:
            ISO date string (YYYY-MM-DD) lower bound filter. Applied to trend
            and bias sections. Session summary and FP/FN use all available data.
        until:
            ISO date string (YYYY-MM-DD) upper bound filter.

        Returns
        -------
        AnalyticsReport — fully populated report object.
        """
        from datetime import datetime, timezone

        logger.info(
            "ReportGenerator: building full report (since=%s, until=%s).", since, until
        )
        report = AnalyticsReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            since=since,
            until=until,
        )

        # Trend aggregation
        report.trend_daily_df = self._trend.daily_action_counts(
            since=since, until=until
        )
        report.trend_weekly_df = self._trend.weekly_action_counts(
            since=since, until=until
        )
        report.action_totals_df = self._trend.action_totals(
            since=since, until=until
        )
        logger.info("ReportGenerator: trend aggregation complete.")

        # Session summaries
        report.session_summary_df = self._session_summary.summarize_all_sessions()
        logger.info("ReportGenerator: session summary complete.")

        # FP/FN rates
        report.fp_fn_rates = self._fp_fn.compute_rates()
        report.reviews_df = self._fp_fn.get_reviews()
        logger.info("ReportGenerator: FP/FN rates complete.")

        # Bias evaluation
        report.bias_report = self._bias.evaluate_dialect_disparity(
            since=since, until=until
        )
        report.annotated_df = self._bias.annotated_decisions_df(
            since=since, until=until
        )
        logger.info("ReportGenerator: bias evaluation complete.")

        return report

    def build_trend_section(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> AnalyticsReport:
        """
        Build only the trend aggregation section of the report.

        Useful for lightweight dashboard refreshes where only the trend section
        needs to be updated.
        """
        from datetime import datetime, timezone

        report = AnalyticsReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            since=since,
            until=until,
        )
        report.trend_daily_df = self._trend.daily_action_counts(since=since, until=until)
        report.trend_weekly_df = self._trend.weekly_action_counts(since=since, until=until)
        report.action_totals_df = self._trend.action_totals(since=since, until=until)
        return report

    def build_bias_section(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> AnalyticsReport:
        """
        Build only the bias evaluation section of the report.

        Suitable for running the bias analysis in isolation (e.g., from the
        Jupyter notebook) without re-running all aggregations.
        """
        from datetime import datetime, timezone

        report = AnalyticsReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            since=since,
            until=until,
        )
        report.bias_report = self._bias.evaluate_dialect_disparity(since=since, until=until)
        report.annotated_df = self._bias.annotated_decisions_df(since=since, until=until)
        return report
