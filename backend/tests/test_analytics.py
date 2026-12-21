"""
tests/test_analytics.py
────────────────────────
Comprehensive tests for the shield_analytics package.

Test coverage
─────────────
  TrendAggregator         — daily/weekly counts, caching, empty DB, date filters
  SessionSummaryAggregator— summary stats, missing sessions, action distribution
  FPFNTracker             — mark_review, compute_rates, Wilson CI, edge cases
  BiasEvaluator           — dialect proxy accuracy, partition logic,
                            disparity computation, proxy limitations
  ReportGenerator         — full and partial report builds
  ReportExporter          — CSV, figure, and Markdown export

NOTE: Tests use a temporary file-based SQLite database (not :memory:) because
each create_engine() call to "sqlite:///:memory:" opens an isolated database.
Analytics modules create their own engine instances, so they must all point at
the same file to share data.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import pytest

# ── Ensure shield_analytics is importable from the repository root ────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session as SyncSession

from shield_analytics.aggregation.trend_aggregator import TrendAggregator
from shield_analytics.aggregation.session_summary import SessionSummaryAggregator
from shield_analytics.evaluation.fp_fn_tracker import FPFNTracker, DecisionReview
from shield_analytics.evaluation.bias_evaluation import (
    BiasEvaluator,
    DialectDisparityReport,
    _wilson_ci,
    AAVE_THRESHOLD,
    SAE_THRESHOLD,
)
from shield_analytics.reporting.report_generator import ReportGenerator
from shield_analytics.reporting.export import ReportExporter, _df_to_markdown_table, _fmt


# ── Shared temp-file database setup ───────────────────────────────────────────

def _make_temp_db():
    """
    Create a temporary SQLite file, initialise all required tables, and return
    (engine, db_url, tmp_path) where the caller must delete tmp_path on teardown.
    """
    from models.tables import Base
    from shield_analytics.evaluation.fp_fn_tracker import _ReviewBase

    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db_url = f"sqlite:///{tmp.name}"

    engine = create_engine(db_url, future=True)

    from sqlalchemy import event as sa_event

    @sa_event.listens_for(engine, "connect")
    def _fk_pragma(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    _ReviewBase.metadata.create_all(engine)
    return engine, db_url, tmp.name


def _populate_db(engine, num_sessions: int = 3, decisions_per_session: int = 4):
    """Seed the database with synthetic session and decision rows."""
    actions = ["allow", "warn", "mute", "mask", "flag"]

    with SyncSession(engine) as session:
        for s_idx in range(num_sessions):
            session.execute(
                text(
                    "INSERT INTO sessions "
                    "(session_id, user_id, created_at, is_active, "
                    " bytes_received, chunks_produced, speech_chunks, dropped_chunks) "
                    "VALUES (:sid, NULL, :created_at, 1, 0, 0, 0, 0)"
                ),
                {
                    "sid": f"sess_{s_idx:03d}",
                    "created_at": f"2024-0{s_idx + 1}-15T10:00:00+00:00",
                },
            )
            for d_idx in range(decisions_per_session):
                action = actions[(s_idx * decisions_per_session + d_idx) % len(actions)]
                session.execute(
                    text(
                        "INSERT INTO decisions "
                        "(session_id, action, reason, fusion_score, emotion, "
                        " emotion_confidence, ser_triggered, transcript, "
                        " asr_success, asr_fallback, toxicity_label, "
                        " toxicity_confidence, ser_latency_ms, asr_latency_ms, "
                        " toxicity_latency_ms, total_latency_ms, timestamp, created_at) "
                        "VALUES (:sid, :action, '', 0.5, 'neutral', :ec, 0, :tx, "
                        "        1, 0, 'non-toxic', :tc, 100, 200, 80, 380, 0.0, :created_at)"
                    ),
                    {
                        "sid": f"sess_{s_idx:03d}",
                        "action": action,
                        "ec": 0.6 + d_idx * 0.05,
                        "tc": 0.3 + d_idx * 0.05,
                        "tx": f"Test transcript {s_idx}-{d_idx}",
                        "created_at": f"2024-0{s_idx + 1}-15T10:{d_idx:02d}:00+00:00",
                    },
                )
        session.commit()


def _cleanup(tmp_name: str) -> None:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# TrendAggregator tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrendAggregator:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()
        _populate_db(self.engine, num_sessions=3, decisions_per_session=5)
        self.aggregator = TrendAggregator(self.db_url)

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_daily_action_counts_returns_dataframe(self):
        df = self.aggregator.daily_action_counts()
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "date" in df.columns
        assert "action" in df.columns
        assert "count" in df.columns

    def test_daily_counts_non_negative(self):
        df = self.aggregator.daily_action_counts()
        assert (df["count"] >= 0).all()

    def test_weekly_action_counts_returns_dataframe(self):
        df = self.aggregator.weekly_action_counts()
        assert isinstance(df, pd.DataFrame)
        assert "week_start" in df.columns

    def test_action_totals_returns_dataframe(self):
        df = self.aggregator.action_totals()
        assert isinstance(df, pd.DataFrame)
        assert "action" in df.columns
        assert "count" in df.columns
        assert "pct" in df.columns

    def test_action_totals_pct_sums_to_100(self):
        df = self.aggregator.action_totals()
        if not df.empty:
            assert abs(df["pct"].sum() - 100.0) < 1.0

    def test_cache_is_used_on_second_call(self):
        df1 = self.aggregator.daily_action_counts()
        df2 = self.aggregator.daily_action_counts()
        assert df1 is df2

    def test_force_refresh_bypasses_cache(self):
        df1 = self.aggregator.daily_action_counts()
        df2 = self.aggregator.daily_action_counts(force_refresh=True)
        assert df1 is not df2
        pd.testing.assert_frame_equal(df1.reset_index(drop=True), df2.reset_index(drop=True))

    def test_invalidate_cache(self):
        _ = self.aggregator.daily_action_counts()
        assert len(self.aggregator._cache) > 0
        self.aggregator.invalidate_cache()
        assert len(self.aggregator._cache) == 0

    def test_empty_db_returns_empty_dataframe(self):
        _, empty_url, tmp2 = _make_temp_db()
        try:
            aggregator = TrendAggregator(empty_url)
            df = aggregator.daily_action_counts()
            assert df.empty
        finally:
            _cleanup(tmp2)

    def test_date_filter_since_reduces_results(self):
        df_all = self.aggregator.daily_action_counts()
        df_filtered = self.aggregator.daily_action_counts(since="2024-02-01", force_refresh=True)
        assert len(df_filtered) <= len(df_all)


# ═══════════════════════════════════════════════════════════════════════════════
# SessionSummaryAggregator tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSessionSummaryAggregator:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()
        _populate_db(self.engine, num_sessions=3, decisions_per_session=4)
        self.aggregator = SessionSummaryAggregator(self.db_url)

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_summarize_all_sessions_returns_dataframe(self):
        df = self.aggregator.summarize_all_sessions()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3

    def test_summary_has_expected_columns(self):
        df = self.aggregator.summarize_all_sessions()
        expected = {"session_id", "total_decisions", "avg_emotion_conf",
                    "avg_toxicity_conf", "avg_fusion_score"}
        assert expected.issubset(set(df.columns))

    def test_total_decisions_correct(self):
        df = self.aggregator.summarize_all_sessions()
        assert (df["total_decisions"] == 4).all()

    def test_avg_scores_in_valid_range(self):
        df = self.aggregator.summarize_all_sessions()
        for col in ["avg_emotion_conf", "avg_toxicity_conf"]:
            if col in df.columns:
                valid = df[col].dropna()
                assert (valid >= 0).all() and (valid <= 1).all()

    def test_summarize_session_returns_series_for_valid_id(self):
        result = self.aggregator.summarize_session("sess_000")
        assert result is not None
        assert isinstance(result, pd.Series)

    def test_summarize_session_returns_none_for_missing_id(self):
        result = self.aggregator.summarize_session("does_not_exist")
        assert result is None

    def test_empty_db_returns_empty_dataframe(self):
        _, empty_url, tmp2 = _make_temp_db()
        try:
            aggregator = SessionSummaryAggregator(empty_url)
            df = aggregator.summarize_all_sessions()
            assert df.empty
        finally:
            _cleanup(tmp2)


# ═══════════════════════════════════════════════════════════════════════════════
# Stored action names: the decision engine writes "flag_for_review"
# ═══════════════════════════════════════════════════════════════════════════════

class TestStoredFlagForReview:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()
        _populate_db(self.engine, num_sessions=1, decisions_per_session=1)  # one "allow"
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE decisions SET action = 'flag_for_review'"))
            self.decision_id = conn.execute(text("SELECT id FROM decisions")).scalar_one()

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_session_summary_counts_it_as_flag(self):
        row = SessionSummaryAggregator(self.db_url).summarize_session("sess_000")
        assert row["action_flag"] == 1

    def test_trends_count_it_as_flag(self):
        totals = TrendAggregator(self.db_url).action_totals()
        assert totals.set_index("action").loc["flag", "count"] == 1
        daily = TrendAggregator(self.db_url).daily_action_counts()
        assert daily.loc[daily["action"] == "flag", "count"].sum() == 1

    def test_review_of_it_is_a_false_positive(self):
        tracker = FPFNTracker(self.db_url)
        tracker.mark_review(decision_id=self.decision_id, reviewer="alice",
                            is_correct=False, correct_action="allow")
        assert tracker.compute_rates()["fp"] == 1


# ═══════════════════════════════════════════════════════════════════════════════
# FPFNTracker tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestFPFNTracker:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()
        _populate_db(self.engine, num_sessions=1, decisions_per_session=6)
        self.tracker = FPFNTracker(self.db_url)

        with self.engine.connect() as conn:
            rows = conn.execute(text("SELECT id, action FROM decisions LIMIT 6")).fetchall()
        self.decision_rows = [(r[0], r[1]) for r in rows]

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_mark_review_correct_decision(self):
        dec_id, _ = self.decision_rows[0]
        review = self.tracker.mark_review(decision_id=dec_id, reviewer="alice", is_correct=True)
        assert review.id is not None
        assert review.decision_id == dec_id
        assert review.is_correct is True

    def test_mark_review_false_positive(self):
        dec_id, _ = self.decision_rows[1]
        review = self.tracker.mark_review(
            decision_id=dec_id, reviewer="bob",
            is_correct=False, correct_action="allow", notes="Sarcasm."
        )
        assert review.is_correct is False
        assert review.correct_action == "allow"

    def test_mark_review_requires_correct_action_when_incorrect(self):
        dec_id, _ = self.decision_rows[2]
        with pytest.raises(ValueError, match="correct_action is required"):
            self.tracker.mark_review(decision_id=dec_id, reviewer="carol", is_correct=False)

    def test_get_reviews_empty_when_no_reviews(self):
        df = self.tracker.get_reviews()
        assert df.empty

    def test_get_reviews_returns_reviews_after_marking(self):
        dec_id, _ = self.decision_rows[0]
        self.tracker.mark_review(decision_id=dec_id, reviewer="alice", is_correct=True)
        df = self.tracker.get_reviews()
        assert len(df) == 1

    def test_get_reviews_filtered_by_decision_id(self):
        for dec_id, _ in self.decision_rows[:3]:
            self.tracker.mark_review(decision_id=dec_id, reviewer="alice", is_correct=True)
        df = self.tracker.get_reviews(decision_id=self.decision_rows[0][0])
        assert len(df) == 1

    def test_compute_rates_no_reviews_returns_empty(self):
        rates = self.tracker.compute_rates()
        assert rates["reviewed_count"] == 0
        assert rates["fpr"] is None

    def test_compute_rates_all_correct(self):
        for dec_id, _ in self.decision_rows:
            self.tracker.mark_review(decision_id=dec_id, reviewer="alice", is_correct=True)
        rates = self.tracker.compute_rates()
        assert rates["fp"] == 0
        assert rates["fn"] == 0

    def test_compute_rates_mixed_reviews(self):
        flagging_ids = [
            dec_id for dec_id, action in self.decision_rows
            if action in {"warn", "mute", "mask", "flag"}
        ]
        for dec_id in flagging_ids[:2]:
            self.tracker.mark_review(
                decision_id=dec_id, reviewer="reviewer",
                is_correct=False, correct_action="allow"
            )
        rates = self.tracker.compute_rates()
        assert rates["fp"] == 2
        assert rates["reviewed_count"] == 2

    def test_compute_rates_uses_the_same_latest_verdict_as_the_queue(self):
        dec_id, _ = self.decision_rows[3]  # mask
        self.tracker.mark_review(dec_id, "reviewer", False, correct_action="allow")
        self.tracker.mark_review(dec_id, "reviewer", True)

        queue = self.tracker.get_session_reviews("sess_000")
        assert len(queue) == 1 and queue[0]["is_correct"] is True
        assert len(self.tracker.get_reviews(dec_id)) == 2  # retain the review history
        rates = self.tracker.compute_rates()
        assert (rates["reviewed_count"], rates["tp"], rates["fp"]) == (1, 1, 0)

    @pytest.mark.parametrize(("row", "correction", "bucket"), [
        (3, "warn", "tp"),  # mask → warn still flags the content
        (0, "flag_for_review", "fn"),
    ])
    def test_compute_rates_classifies_the_corrected_action(self, row, correction, bucket):
        dec_id, _ = self.decision_rows[row]
        self.tracker.mark_review(dec_id, "reviewer", False, correct_action=correction)

        rates = self.tracker.compute_rates()
        assert rates["reviewed_count"] == 1
        assert rates[bucket] == 1

    def test_mark_review_rejects_unknown_correction(self):
        dec_id, _ = self.decision_rows[0]
        with pytest.raises(ValueError, match="correct_action must be a moderation action"):
            self.tracker.mark_review(dec_id, "reviewer", False, correct_action="unknown")

    def test_compute_rates_excludes_unusable_legacy_correction(self):
        dec_id, _ = self.decision_rows[3]
        review = self.tracker.mark_review(dec_id, "reviewer", False, correct_action="allow")
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE decision_reviews SET correct_action = '' WHERE id = :id"),
                         {"id": review.id})

        assert self.tracker.get_session_reviews("sess_000")[0]["correct_action"] == ""
        assert self.tracker.compute_rates()["reviewed_count"] == 0

    def test_compute_rates_does_not_crash(self):
        dec_id, action = self.decision_rows[0]
        is_correct = action == "allow"
        self.tracker.mark_review(
            decision_id=dec_id, reviewer="r",
            is_correct=is_correct,
            correct_action=None if is_correct else "allow",
        )
        rates = self.tracker.compute_rates()
        assert rates is not None


class TestWilsonCI:

    def test_zero_total(self):
        lo, hi = FPFNTracker._wilson_ci(0, 0)
        assert lo == 0.0 and hi == 0.0

    def test_bounds_in_range(self):
        lo, hi = FPFNTracker._wilson_ci(5, 20)
        assert 0.0 <= lo <= hi <= 1.0

    def test_all_positive(self):
        lo, hi = FPFNTracker._wilson_ci(10, 10)
        assert hi <= 1.0 and lo >= 0.0

    def test_50_percent(self):
        lo, hi = FPFNTracker._wilson_ci(50, 100)
        assert lo < 0.5 < hi


# ═══════════════════════════════════════════════════════════════════════════════
# BiasEvaluator — dialect proxy tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestDialectProxy:

    def setup_method(self):
        _, url, self._tmp = _make_temp_db()
        self.evaluator = BiasEvaluator(url)

    def teardown_method(self):
        _cleanup(self._tmp)

    def test_empty_string_is_uncertain(self):
        _, label = self.evaluator.predict_dialect("")
        assert label == "UNCERTAIN"

    def test_very_short_text_is_uncertain(self):
        _, label = self.evaluator.predict_dialect("hi yo")
        assert label == "UNCERTAIN"

    def test_aave_heavy_text_scores_higher_than_formal(self):
        aave = "bruh deadass finna imma y'all ain't got no cuh fasho fr ong bet"
        sae = "The quick brown fox jumped over the lazy dog in the morning sunshine."
        score_a, _ = self.evaluator.predict_dialect(aave)
        score_s, _ = self.evaluator.predict_dialect(sae)
        assert score_a > score_s

    def test_plain_english_label_not_aave(self):
        text = "The meeting is scheduled for three o'clock in the afternoon tomorrow."
        score, label = self.evaluator.predict_dialect(text)
        assert label in {"SAE", "UNCERTAIN"}
        assert score < AAVE_THRESHOLD

    def test_habitual_be_increases_score(self):
        with_be = "she be singing every morning and they be dancing in the streets every day"
        without_be = "she sings every morning and they dance in the streets every day always"
        score_w, _ = self.evaluator.predict_dialect(with_be)
        score_wo, _ = self.evaluator.predict_dialect(without_be)
        assert score_w >= score_wo

    def test_double_negation_increases_score(self):
        with_neg = "I ain't got no money and she don't have nothing to say about it"
        without_neg = "I do not have any money and she does not have anything to say"
        score_w, _ = self.evaluator.predict_dialect(with_neg)
        score_wo, _ = self.evaluator.predict_dialect(without_neg)
        assert score_w >= score_wo

    def test_score_in_valid_range(self):
        for text in [
            "bruh deadass finna tryna lowkey fam",
            "The United States Constitution was ratified in seventeen eighty nine.",
        ]:
            score, label = self.evaluator.predict_dialect(text)
            assert 0.0 <= score <= 1.0
            assert label in {"AAVE", "SAE", "UNCERTAIN"}

    def test_label_consistent_with_thresholds(self):
        for text in [
            "bruh finna tryna deadass y'all ain't lowkey no cap bet fr ong",
            "The parliamentary committee convened to deliberate on the proposed legislation.",
        ]:
            score, label = self.evaluator.predict_dialect(text)
            if score >= AAVE_THRESHOLD:
                assert label == "AAVE"
            elif score < SAE_THRESHOLD:
                assert label == "SAE"
            else:
                assert label == "UNCERTAIN"


# ═══════════════════════════════════════════════════════════════════════════════
# BiasEvaluator — integration tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestBiasEvaluator:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()

        with SyncSession(self.engine) as session:
            session.execute(
                text(
                    "INSERT INTO sessions (session_id, user_id, created_at, is_active, "
                    "bytes_received, chunks_produced, speech_chunks, dropped_chunks) "
                    "VALUES ('bias_sess', NULL, '2024-01-01T00:00:00+00:00', 0, 0, 0, 0, 0)"
                )
            )
            transcripts = [
                "bruh deadass finna tryna lowkey no cap y'all ain't got nothing fr ong bet",
                "The weather today is quite pleasant and suitable for outdoor activities.",
                "she be singing every day and they be dancing around the room all night",
                "According to the latest research findings the results are inconclusive.",
                "imma finna go home ain't got no time for this fasho fr ong bet lowkey",
                "The committee will reconvene at the scheduled time to review the agenda.",
            ]
            actions = ["mute", "allow", "warn", "allow", "flag", "allow"]
            for tx, action in zip(transcripts, actions):
                session.execute(
                    text(
                        "INSERT INTO decisions (session_id, action, reason, fusion_score, "
                        "emotion, emotion_confidence, ser_triggered, transcript, asr_success, "
                        "asr_fallback, toxicity_label, toxicity_confidence, ser_latency_ms, "
                        "asr_latency_ms, toxicity_latency_ms, total_latency_ms, timestamp, "
                        "created_at) VALUES ('bias_sess', :action, '', 0.5, 'neutral', 0.5, 0, "
                        ":tx, 1, 0, 'non-toxic', 0.3, 100, 200, 80, 380, 0.0, "
                        "'2024-01-01T10:00:00+00:00')"
                    ),
                    {"action": action, "tx": tx},
                )
            session.commit()

        self.evaluator = BiasEvaluator(self.db_url, min_partition_size=1)

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_annotated_df_has_dialect_columns(self):
        df = self.evaluator.annotated_decisions_df()
        assert not df.empty
        assert "dialect_score" in df.columns
        assert "dialect_label" in df.columns

    def test_dialect_labels_are_valid(self):
        df = self.evaluator.annotated_decisions_df()
        assert df["dialect_label"].isin({"AAVE", "SAE", "UNCERTAIN"}).all()

    def test_evaluate_returns_report_instance(self):
        report = self.evaluator.evaluate_dialect_disparity()
        assert isinstance(report, DialectDisparityReport)

    def test_total_matches_annotated_count(self):
        annotated = self.evaluator.annotated_decisions_df()
        report = self.evaluator.evaluate_dialect_disparity()
        assert report.total_evaluated == len(annotated)

    def test_partition_counts_sum_to_total(self):
        report = self.evaluator.evaluate_dialect_disparity()
        assert (
            report.aave_count + report.sae_count + report.uncertain_count
            == report.total_evaluated
        )

    def test_proxy_limitations_listed(self):
        report = self.evaluator.evaluate_dialect_disparity()
        assert len(report.proxy_limitations) > 0

    def test_summary_text_mentions_dialect(self):
        report = self.evaluator.evaluate_dialect_disparity()
        assert "dialect" in report.summary_text().lower()

    def test_empty_db_is_inconclusive(self):
        _, empty_url, tmp2 = _make_temp_db()
        try:
            ev = BiasEvaluator(empty_url)
            report = ev.evaluate_dialect_disparity()
            assert not report.is_conclusive
            assert len(report.inconclusiveness_reasons) > 0
        finally:
            _cleanup(tmp2)

    def test_large_min_partition_is_inconclusive(self):
        ev = BiasEvaluator(self.db_url, min_partition_size=1000)
        report = ev.evaluate_dialect_disparity()
        assert not report.is_conclusive

    def test_wilson_ci_consistency(self):
        lo1, hi1 = _wilson_ci(10, 30)
        lo2, hi2 = FPFNTracker._wilson_ci(10, 30)
        # Module-level helper rounds to 4dp; tracker uses raw floats.
        # 1e-3 tolerance comfortably covers the rounding difference.
        assert abs(lo1 - lo2) < 1e-3
        assert abs(hi1 - hi2) < 1e-3


# ═══════════════════════════════════════════════════════════════════════════════
# ReportGenerator tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestReportGenerator:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()
        _populate_db(self.engine, num_sessions=2, decisions_per_session=4)
        self.generator = ReportGenerator(self.db_url)

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_build_full_report_returns_report(self):
        from shield_analytics.reporting.report_generator import AnalyticsReport
        report = self.generator.build_full_report()
        assert isinstance(report, AnalyticsReport)

    def test_full_report_has_generated_at(self):
        report = self.generator.build_full_report()
        assert report.generated_at != ""

    def test_full_report_trend_dfs_present(self):
        report = self.generator.build_full_report()
        assert isinstance(report.trend_daily_df, pd.DataFrame)
        assert isinstance(report.trend_weekly_df, pd.DataFrame)
        assert isinstance(report.action_totals_df, pd.DataFrame)

    def test_full_report_session_summary_correct_count(self):
        report = self.generator.build_full_report()
        assert len(report.session_summary_df) == 2

    def test_full_report_fp_fn_rates_dict(self):
        report = self.generator.build_full_report()
        assert isinstance(report.fp_fn_rates, dict)
        assert "reviewed_count" in report.fp_fn_rates

    def test_full_report_bias_report_present(self):
        report = self.generator.build_full_report()
        assert report.bias_report is not None

    def test_trend_only_no_bias(self):
        report = self.generator.build_trend_section()
        assert report.bias_report is None

    def test_bias_only_no_trend(self):
        report = self.generator.build_bias_section()
        assert report.bias_report is not None
        assert report.trend_daily_df.empty

    def test_render_figures_does_not_crash(self):
        report = self.generator.build_full_report()
        try:
            fig = report.render_figures()
            import matplotlib.pyplot as plt
            plt.close(fig)
            assert fig is not None
        except ImportError:
            pytest.skip("matplotlib not installed")


# ═══════════════════════════════════════════════════════════════════════════════
# ReportExporter tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestReportExporter:

    def setup_method(self):
        self.engine, self.db_url, self._tmp = _make_temp_db()
        _populate_db(self.engine, num_sessions=2, decisions_per_session=3)
        self.report = ReportGenerator(self.db_url).build_full_report()

    def teardown_method(self):
        self.engine.dispose()
        _cleanup(self._tmp)

    def test_export_csv_creates_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = ReportExporter(output_dir=tmpdir, overwrite=True)
            written = exporter.export_csv(self.report)
            assert len(written) > 0
            for path in written:
                assert Path(path).exists()

    def test_export_markdown_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = ReportExporter(output_dir=tmpdir, overwrite=True)
            path = exporter.export_markdown(self.report)
            assert path is not None
            content = Path(path).read_text(encoding="utf-8")
            assert "S.H.I.E.L.D." in content

    def test_markdown_mentions_dialect_based(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = ReportExporter(output_dir=tmpdir, overwrite=True)
            path = exporter.export_markdown(self.report)
            content = Path(path).read_text(encoding="utf-8")
            assert "dialect-based" in content.lower()

    def test_export_full_returns_csv_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = ReportExporter(output_dir=tmpdir, overwrite=True)
            result = exporter.export(self.report)
            assert len(result["csv"]) > 0
            assert len(result["markdown"]) > 0

    def test_timestamp_in_filename_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = ReportExporter(output_dir=tmpdir, overwrite=False)
            path = exporter.export_markdown(self.report)
            assert exporter._timestamp in path

    def test_output_dir_created_automatically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = os.path.join(tmpdir, "nested_output")
            ReportExporter(output_dir=new_dir, overwrite=True)
            assert Path(new_dir).exists()


# ═══════════════════════════════════════════════════════════════════════════════
# Helper function tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestHelpers:

    def test_df_to_markdown_table_basic(self):
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        result = _df_to_markdown_table(df)
        assert "| a | b |" in result
        assert "|---|---|" in result

    def test_df_to_markdown_table_empty(self):
        df = pd.DataFrame()
        result = _df_to_markdown_table(df)
        assert "Empty" in result

    def test_df_to_markdown_table_truncates(self):
        df = pd.DataFrame({"x": range(100)})
        result = _df_to_markdown_table(df, max_rows=10)
        assert "90 more rows" in result

    def test_fmt_none(self):
        assert _fmt(None) == "\u2014"

    def test_fmt_float(self):
        assert _fmt(0.1234) == "0.1234"

    def test_fmt_rounds(self):
        assert _fmt(0.123456789) == "0.1235"
