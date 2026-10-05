"""
shield_analytics/reporting/export.py
─────────────────────────────────────
Export analytics reports to file formats usable in research papers and
dashboard integrations.

Supported export formats
─────────────────────────
  CSV  — Raw aggregate tables (trend, session summary, reviews).
  PNG  — Static figures at configurable DPI (default 150).
  SVG  — Vector figures for lossless embedding in LaTeX / Word.
  MD   — Structured Markdown report document with tables and embedded metrics.

Design
──────
- Each export function is independent; callers can invoke them individually
  or use ``ReportExporter.export()`` to run all formats in one call.
- Output directory is created if it does not already exist.
- File names are deterministic and timestamped so that multiple export runs
  do not overwrite each other (unless ``overwrite=True``).

Usage
─────
    from shield_analytics.reporting.export import ReportExporter
    from shield_analytics.reporting.report_generator import ReportGenerator

    generator = ReportGenerator(database_url="sqlite:///shield.db")
    report    = generator.build_full_report()

    exporter = ReportExporter(output_dir="./analytics_output")
    paths    = exporter.export(report)
    print(paths)
"""

from __future__ import annotations

import csv
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ReportExporter:
    """
    Export an AnalyticsReport to multiple file formats.

    Parameters
    ----------
    output_dir:
        Directory where exported files are written.
        Created automatically if absent.
    overwrite:
        When False (default), generated filenames include a UTC timestamp so
        successive exports never overwrite previous ones.
        When True, fixed filenames are used and existing files are replaced.
    """

    def __init__(self, output_dir: str, overwrite: bool = False) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.overwrite = overwrite
        self._timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # ── Public API ─────────────────────────────────────────────────────────────

    def export(self, report) -> dict[str, list[str]]:
        """
        Export all sections of an AnalyticsReport to all supported formats.

        Parameters
        ----------
        report:
            An ``AnalyticsReport`` instance (from ReportGenerator).

        Returns
        -------
        dict mapping format label → list of written file paths.
        """
        written: dict[str, list[str]] = {"csv": [], "figure": [], "markdown": []}

        # CSV exports
        written["csv"].extend(self.export_csv(report))

        # Figure export (PNG + SVG)
        fig_paths = self.export_figures(report)
        written["figure"].extend(fig_paths)

        # Markdown report
        md_path = self.export_markdown(report)
        if md_path:
            written["markdown"].append(md_path)

        total = sum(len(v) for v in written.values())
        logger.info(
            "ReportExporter: exported %d file(s) to '%s'.", total, self.output_dir
        )
        return written

    def export_csv(self, report) -> list[str]:
        """
        Write all aggregate DataFrames to CSV files.

        Files produced
        ──────────────
          trend_daily.csv         — Daily action counts.
          trend_weekly.csv        — Weekly action counts.
          action_totals.csv       — Overall action distribution.
          session_summary.csv     — Per-session statistics.
          fp_fn_reviews.csv       — Human review rows.
          bias_annotated.csv      — Decisions with dialect proxy annotations.
        """
        written = []

        exports = [
            (report.trend_daily_df, "trend_daily"),
            (report.trend_weekly_df, "trend_weekly"),
            (report.action_totals_df, "action_totals"),
            (report.session_summary_df, "session_summary"),
            (report.reviews_df, "fp_fn_reviews"),
            (report.annotated_df, "bias_annotated"),
        ]
        for df, name in exports:
            if df is not None and not df.empty:
                path = self._resolve_path(f"{name}.csv")
                df.to_csv(path, index=False)
                written.append(str(path))
                logger.debug("ReportExporter: wrote %s (%d rows).", path, len(df))

        return written

    def export_figures(self, report, dpi: int = 150) -> list[str]:
        """
        Render and save figures as PNG and SVG.

        Parameters
        ----------
        dpi:
            Resolution for the PNG export (default 150 dpi).

        Returns
        -------
        List of written file paths.
        """
        written = []
        try:
            fig = report.render_figures()
        except Exception as exc:
            logger.warning(
                "ReportExporter: figure rendering failed — %s. Skipping.", exc
            )
            return written

        png_path = self._resolve_path("report_figures.png")
        svg_path = self._resolve_path("report_figures.svg")

        try:
            fig.savefig(str(png_path), dpi=dpi, bbox_inches="tight")
            written.append(str(png_path))
            logger.debug("ReportExporter: wrote PNG figure '%s'.", png_path)
        except Exception as exc:
            logger.warning("ReportExporter: PNG save failed — %s", exc)

        try:
            fig.savefig(str(svg_path), format="svg", bbox_inches="tight")
            written.append(str(svg_path))
            logger.debug("ReportExporter: wrote SVG figure '%s'.", svg_path)
        except Exception as exc:
            logger.warning("ReportExporter: SVG save failed — %s", exc)

        try:
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception:
            pass

        return written

    def export_markdown(self, report) -> Optional[str]:
        """
        Write a structured Markdown report document.

        The document is designed to be usable directly as a draft of the
        research paper's results section.

        Returns
        -------
        Path to the written file, or None if writing failed.
        """
        path = self._resolve_path("analytics_report.md")
        try:
            content = self._build_markdown(report)
            path.write_text(content, encoding="utf-8")
            logger.debug("ReportExporter: wrote Markdown report '%s'.", path)
            return str(path)
        except Exception as exc:
            logger.warning("ReportExporter: Markdown export failed — %s", exc)
            return None

    # ── Markdown builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_markdown(report) -> str:
        """Assemble the full Markdown report document."""
        lines: list[str] = []

        lines += [
            "# S.H.I.E.L.D. Analytics Report",
            "",
            f"**Generated at:** {report.generated_at}  ",
            f"**Date range:** {report.since or 'all time'} → {report.until or 'now'}",
            "",
            "---",
            "",
        ]

        # Section 1: Trend Aggregation
        lines += [
            "## 1. Trend Aggregation",
            "",
            "### 1.1 Overall Action Distribution",
            "",
        ]
        if not report.action_totals_df.empty:
            lines.append(_df_to_markdown_table(report.action_totals_df))
        else:
            lines.append("_No decision data available._")

        lines += [
            "",
            "### 1.2 Daily Action Counts",
            "",
            "_See `trend_daily.csv` for the full time series._",
            "",
            "### 1.3 Weekly Action Counts",
            "",
            "_See `trend_weekly.csv` for the full time series._",
            "",
            "---",
            "",
        ]

        # Section 2: Session Summaries
        lines += [
            "## 2. Per-Session Summary Statistics",
            "",
        ]
        if not report.session_summary_df.empty:
            avg_decisions = report.session_summary_df["total_decisions"].mean()
            avg_emotion = report.session_summary_df["avg_emotion_conf"].mean()
            avg_toxicity = report.session_summary_df["avg_toxicity_conf"].mean()
            num_sessions = len(report.session_summary_df)
            lines += [
                f"| Metric | Value |",
                f"|--------|-------|",
                f"| Total sessions | {num_sessions} |",
                f"| Mean decisions / session | {avg_decisions:.1f} |",
                f"| Mean emotion confidence | {avg_emotion:.3f} |",
                f"| Mean toxicity confidence | {avg_toxicity:.3f} |",
                "",
                "_Full per-session table in `session_summary.csv`._",
            ]
        else:
            lines.append("_No session data available._")

        lines += ["", "---", ""]

        # Section 3: FP/FN Tracking
        rates = report.fp_fn_rates
        lines += [
            "## 3. False-Positive / False-Negative Tracking",
            "",
            "> **Note:** Rates are computed from human-reviewed decisions only. "
            "Unreviewed decisions are excluded.",
            "",
        ]
        if rates and rates.get("reviewed_count", 0) > 0:
            lines += [
                f"| Metric | Value |",
                f"|--------|-------|",
                f"| Reviewed decisions | {rates['reviewed_count']} |",
                f"| True Positives (TP) | {rates['tp']} |",
                f"| True Negatives (TN) | {rates['tn']} |",
                f"| False Positives (FP) | {rates['fp']} |",
                f"| False Negatives (FN) | {rates['fn']} |",
                f"| FP Rate | {_fmt(rates.get('fpr'))} |",
                f"| FN Rate | {_fmt(rates.get('fnr'))} |",
                f"| Precision | {_fmt(rates.get('precision'))} |",
                f"| Recall | {_fmt(rates.get('recall'))} |",
                f"| F1 | {_fmt(rates.get('f1'))} |",
            ]
            if rates.get("fpr_ci_95"):
                lines.append(
                    f"| FPR 95% CI | [{rates['fpr_ci_95'][0]:.4f}, {rates['fpr_ci_95'][1]:.4f}] |"
                )
            if rates.get("fnr_ci_95"):
                lines.append(
                    f"| FNR 95% CI | [{rates['fnr_ci_95'][0]:.4f}, {rates['fnr_ci_95'][1]:.4f}] |"
                )
        else:
            lines.append("_No reviewed decisions found. FP/FN rates are not available._")

        lines += ["", "---", ""]

        # Section 4: Dialect-Based Bias Evaluation
        lines += [
            "## 4. Dialect-Based Bias / Fairness Evaluation",
            "",
            "> **Framing:** All metrics in this section are **dialect-based**, not "
            "demographic or racial. Transcripts are partitioned using an automated "
            "dialect-prediction proxy. Results are conditioned on that proxy's "
            "partition, not on ground-truth dialect labels. See proxy limitations below.",
            "",
        ]
        if report.bias_report is not None:
            br = report.bias_report
            lines += [
                "### 4.1 Partition Sizes",
                "",
                f"| Group | Count |",
                f"|-------|-------|",
                f"| AAVE (proxy-classified) | {br.aave_count} |",
                f"| SAE (proxy-classified) | {br.sae_count} |",
                f"| Uncertain / excluded | {br.uncertain_count} |",
                f"| **Total evaluated** | **{br.total_evaluated}** |",
                "",
            ]
            if br.aave_flagging_rate is not None:
                lines += [
                    "### 4.2 Flagging Rate Disparity (dialect-based)",
                    "",
                    f"| Group | Flagging Rate |",
                    f"|-------|---------------|",
                    f"| AAVE (proxy) | {br.aave_flagging_rate:.3f} |",
                    f"| SAE (proxy) | {br.sae_flagging_rate:.3f} |",
                    f"| **Gap (AAVE − SAE)** | **{br.flagging_rate_gap:+.3f}** |",
                ]
                if br.flagging_chi2_pvalue is not None:
                    sig = "p < 0.05" if br.flagging_chi2_pvalue < 0.05 else "p ≥ 0.05"
                    lines.append(f"| Chi-squared p-value | {br.flagging_chi2_pvalue:.4f} ({sig}) |")
                lines.append("")

            if br.aave_fpr is not None:
                lines += [
                    "### 4.3 FPR Disparity (from reviewed decisions, dialect-based)",
                    "",
                    f"| Group | FPR | 95% CI |",
                    f"|-------|-----|--------|",
                    f"| AAVE (proxy) | {br.aave_fpr:.3f} | [{br.aave_fpr_ci_95[0]:.3f}, {br.aave_fpr_ci_95[1]:.3f}] |",
                    f"| SAE (proxy)  | {br.sae_fpr:.3f} | [{br.sae_fpr_ci_95[0]:.3f}, {br.sae_fpr_ci_95[1]:.3f}] |",
                    f"| **FPR Gap** | **{br.fpr_gap:+.3f}** | — |",
                    "",
                ]

            if not br.is_conclusive:
                lines += [
                    "### 4.4 Conclusiveness Assessment",
                    "",
                    "**This evaluation is inconclusive.** Reasons:",
                    "",
                ]
                for reason in br.inconclusiveness_reasons:
                    lines.append(f"- {reason}")
                lines.append("")

            lines += [
                "### 4.5 Proxy Limitations",
                "",
            ]
            for limitation in br.proxy_limitations:
                lines.append(f"- {limitation}")

        else:
            lines.append("_Bias evaluation not available._")

        lines += ["", "---", ""]

        # Footer
        lines += [
            "## Appendix: Data Files",
            "",
            "| File | Contents |",
            "|------|----------|",
            "| `trend_daily.csv` | Daily action counts by type |",
            "| `trend_weekly.csv` | Weekly action counts by type |",
            "| `action_totals.csv` | Aggregate action distribution |",
            "| `session_summary.csv` | Per-session statistics |",
            "| `fp_fn_reviews.csv` | Human review records |",
            "| `bias_annotated.csv` | Decisions with dialect proxy scores |",
            "| `report_figures.png` | Multi-panel analytics figure (150 dpi) |",
            "| `report_figures.svg` | Multi-panel analytics figure (vector) |",
            "",
        ]

        return "\n".join(lines)

    # ── Path helpers ───────────────────────────────────────────────────────────

    def _resolve_path(self, filename: str) -> Path:
        """Return the output path for a file, optionally timestamped."""
        if self.overwrite:
            return self.output_dir / filename
        stem, suffix = filename.rsplit(".", 1)
        return self.output_dir / f"{stem}_{self._timestamp}.{suffix}"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _df_to_markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Convert a small DataFrame to a Markdown table string."""
    if df.empty:
        return "_Empty table._"

    subset = df.head(max_rows)
    header = "| " + " | ".join(str(c) for c in subset.columns) + " |"
    separator = "|" + "|".join("---" for _ in subset.columns) + "|"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in subset.itertuples(index=False)
    ]
    parts = [header, separator] + rows
    if len(df) > max_rows:
        parts.append(f"_… {len(df) - max_rows} more rows — see CSV export._")
    return "\n".join(parts)


def _fmt(value: Optional[float]) -> str:
    """Format a float for the Markdown table, returning '—' for None."""
    if value is None:
        return "—"
    return f"{value:.4f}"
