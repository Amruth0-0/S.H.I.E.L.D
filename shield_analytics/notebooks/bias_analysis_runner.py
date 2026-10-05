"""
shield_analytics/notebooks/bias_analysis_runner.py
───────────────────────────────────────────────────
Standalone script version of the bias analysis notebook.

This script reproduces the full bias analysis workflow in plain Python so it
can be run without a Jupyter kernel. The same analysis can be performed
interactively in a notebook by calling each section sequentially.

Usage
─────
    cd "C:/Major Project/S.H.I.E.L.D"
    python shield_analytics/notebooks/bias_analysis_runner.py \\
        --database sqlite:///backend/shield.db \\
        --output ./analytics_output

Arguments
─────────
  --database   SQLAlchemy database URL (default: sqlite:///backend/shield.db)
  --output     Directory for exported report files (default: ./analytics_output)
  --since      Optional ISO date lower bound (YYYY-MM-DD)
  --until      Optional ISO date upper bound (YYYY-MM-DD)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def run_bias_analysis(
    database_url: str,
    output_dir: str,
    since: str | None = None,
    until: str | None = None,
) -> None:
    """
    Execute the full bias analysis workflow and export the report.

    Steps
    ─────
    1. Connect to the database and check for available decisions.
    2. Run the dialect proxy on all transcripts with successful ASR.
    3. Partition into AAVE / SAE / UNCERTAIN groups.
    4. Compute per-partition flagging rates and FPR (if reviews exist).
    5. Generate and print the disparity report.
    6. Export CSV data, figures, and Markdown report.
    """
    # ── Step 0: Validate imports ───────────────────────────────────────────────
    try:
        from shield_analytics.evaluation.bias_evaluation import BiasEvaluator
        from shield_analytics.reporting.report_generator import ReportGenerator
        from shield_analytics.reporting.export import ReportExporter
    except ImportError as exc:
        logger.error(
            "Import failed: %s\n"
            "Ensure shield_analytics is on your PYTHONPATH and dependencies are "
            "installed (pandas, sqlalchemy, matplotlib, scipy).",
            exc,
        )
        sys.exit(1)

    # ── Step 1: Annotate decisions with dialect proxy ──────────────────────────
    logger.info("=" * 60)
    logger.info("S.H.I.E.L.D. Dialect Bias Analysis")
    logger.info("=" * 60)
    logger.info("Database: %s", database_url)
    logger.info("Date range: %s → %s", since or "all time", until or "now")
    logger.info("")

    evaluator = BiasEvaluator(database_url)
    annotated_df = evaluator.annotated_decisions_df(since=since, until=until)

    if annotated_df.empty:
        logger.warning(
            "No decisions found in the database for the specified date range. "
            "Populate the database with session data first."
        )
        sys.exit(0)

    logger.info("Total decisions with ASR transcripts: %d", len(annotated_df))
    label_counts = annotated_df["dialect_label"].value_counts()
    for label, count in label_counts.items():
        pct = count / len(annotated_df) * 100
        logger.info("  %-10s %d (%.1f%%)", label, count, pct)

    # ── Step 2: Run disparity evaluation ──────────────────────────────────────
    logger.info("")
    logger.info("Running disparity evaluation...")
    bias_report = evaluator.evaluate_dialect_disparity(since=since, until=until)

    # ── Step 3: Print the report ───────────────────────────────────────────────
    print("")
    print(bias_report.summary_text())

    # ── Step 4: Build and export the full report ───────────────────────────────
    logger.info("Building full analytics report...")
    generator = ReportGenerator(database_url)
    report = generator.build_full_report(since=since, until=until)

    exporter = ReportExporter(output_dir=output_dir, overwrite=False)
    paths = exporter.export(report)

    logger.info("")
    logger.info("Export complete. Files written:")
    for fmt, file_list in paths.items():
        for fp in file_list:
            logger.info("  [%s] %s", fmt.upper(), fp)

    # ── Step 5: Print conclusiveness summary ───────────────────────────────────
    logger.info("")
    if bias_report.is_conclusive:
        logger.info("CONCLUSION: The evaluation supports a reportable finding.")
        if bias_report.flagging_rate_gap is not None:
            logger.info(
                "Dialect-based flagging rate gap (AAVE − SAE): %+.3f",
                bias_report.flagging_rate_gap,
            )
    else:
        logger.info("CONCLUSION: The evaluation is INCONCLUSIVE.")
        for reason in bias_report.inconclusiveness_reasons:
            logger.info("  — %s", reason)

    logger.info("")
    logger.info(
        "Note: All findings are dialect-based (proxy-classified), NOT demographic."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run S.H.I.E.L.D. dialect bias analysis and export report."
    )
    parser.add_argument(
        "--database",
        default="sqlite:///backend/shield.db",
        help="SQLAlchemy database URL (default: sqlite:///backend/shield.db)",
    )
    parser.add_argument(
        "--output",
        default="./analytics_output",
        help="Output directory for exported report files (default: ./analytics_output)",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Optional ISO date lower bound (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--until",
        default=None,
        help="Optional ISO date upper bound (YYYY-MM-DD)",
    )
    args = parser.parse_args()
    run_bias_analysis(
        database_url=args.database,
        output_dir=args.output,
        since=args.since,
        until=args.until,
    )


if __name__ == "__main__":
    main()
