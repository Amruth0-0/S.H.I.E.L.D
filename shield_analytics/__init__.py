"""
shield_analytics
────────────────
Aggregation, evaluation, and reporting pipeline for S.H.I.E.L.D. moderation history.

Sub-packages
────────────
  aggregation/   — Trend aggregation and per-session summary statistics.
  evaluation/    — False-positive/negative tracking and dialect-based bias measurement.
  reporting/     — Report generation and export utilities.
  notebooks/     — Jupyter notebooks for interactive bias analysis.

Entry points
────────────
  from shield_analytics.aggregation.trend_aggregator import TrendAggregator
  from shield_analytics.aggregation.session_summary import SessionSummaryAggregator
  from shield_analytics.evaluation.fp_fn_tracker import FPFNTracker
  from shield_analytics.evaluation.bias_evaluation import BiasEvaluator
  from shield_analytics.reporting.report_generator import ReportGenerator
  from shield_analytics.reporting.export import ReportExporter
"""

__version__ = "0.1.0"
