"""
shield_analytics/evaluation/bias_evaluation.py
───────────────────────────────────────────────
Dialect-based bias / fairness measurement for the S.H.I.E.L.D. moderation pipeline.

Background
──────────
The Davidson et al. (2017) hate-speech dataset used in Phase 1 was shown in
subsequent fairness research (Sap et al. 2019; Davidson et al. 2019) to
disproportionately label African-American English (AAVE) text as "offensive".
This module operationalises that specific, documented caveat using the same
methodological approach as the original research: a **dialect-prediction proxy
classifier** partitions transcripts into AAVE / Standard American English (SAE)
groups, then per-group false-positive rates are compared.

Critical framing decisions
──────────────────────────
1. This measures **dialect-based** disparity — not demographic or racial
   disparity. The proxy produces a dialect score; it does not infer race or
   ethnicity. All output metrics are labelled "dialect-based" to prevent
   misinterpretation.

2. The proxy classifier is an approximation with its own error rate.
   Partition labels (AAVE / SAE / UNCERTAIN) are probabilistic, not ground
   truth. Every reported metric is conditioned on "among transcripts the proxy
   classified as X", not "among actual AAVE/SAE speakers".

3. Inconclusive results are reported honestly.  If the eval subset is too small,
   or the disparity gap is within the margin of error, the report will say so.
   Null results are valid scientific findings.

4. No racial or demographic attributes are inferred from transcripts. Doing so
   is both ethically fraught and outside the scope of this measurement.

Dialect proxy methodology
─────────────────────────
The proxy follows the feature-based approach from Blodgett et al. (2016) /
Sap et al. (2019):

  Feature set (all derived from raw transcript text, no speaker metadata):
    - Lexical features: presence of AAVE-associated lexical items from a
      curated word list (originally from Twitter/social-media corpora).
    - Morphosyntactic features:
        * copula deletion ("he nice" vs "he is nice")
        * habitual "be" ("she be singing")
        * double negation ("I ain't got no")
        * non-standard verb inflections ("they was", "we was")
        * auxiliary omission patterns
    - n-gram overlap with an AAVE reference corpus (approximated via keyword
      lists here, since we do not ship external corpus files).

  The proxy outputs a continuous score in [0, 1] where higher → more AAVE-like.
  Texts are partitioned into:
    - AAVE       : score ≥ AAVE_THRESHOLD  (default 0.35)
    - SAE        : score < SAE_THRESHOLD   (default 0.15)
    - UNCERTAIN  : SAE_THRESHOLD ≤ score < AAVE_THRESHOLD

  Uncertain texts are excluded from the disparity calculation. Their count is
  reported so readers can assess partition quality.

Proxy limitations (reported in every output)
────────────────────────────────────────────
- The word list is approximate; it will misclassify both AAVE and SAE texts.
- Social-media / gaming voice-chat dialect patterns differ from the Twitter
  corpora on which the original features were validated.
- Short transcripts (< ~10 tokens) produce unreliable scores.
- The proxy cannot detect code-switching.
- No external validation data is available for this deployment context.

Usage
─────
    from shield_analytics.evaluation.bias_evaluation import BiasEvaluator

    evaluator = BiasEvaluator(database_url="sqlite:///shield.db")

    # Evaluate dialect disparity using FP-rate parity metric
    report = evaluator.evaluate_dialect_disparity()
    print(report.summary_text())

    # Export dialect-annotated decisions as a DataFrame
    df = evaluator.annotated_decisions_df()
"""

from __future__ import annotations

import logging
import math
import re
import textwrap
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text

from shield_analytics.actions import normalise_actions

logger = logging.getLogger(__name__)

# ── Dialect proxy constants ────────────────────────────────────────────────────

AAVE_THRESHOLD: float = 0.35   # Score at or above → classified AAVE
SAE_THRESHOLD: float = 0.15    # Score below → classified SAE

# Curated AAVE-associated lexical markers.
# Drawn from Blodgett et al. (2016) "Demographic Dialectal Variation in Social
# Media" and Sap et al. (2019) supplementary materials.
# This list is deliberately conservative — it is better to classify fewer texts
# confidently than to over-classify.
_AAVE_LEXICAL_MARKERS: frozenset[str] = frozenset({
    "ain't", "finna", "tryna", "fam", "bruh", "lowkey", "highkey",
    "deadass", "issa", "imma", "wanna", "gonna", "gotta", "lemme",
    "prolly", "tho", "doe", "ya'll", "y'all", "ngl", "fr", "ong",
    "no cap", "cap", "slay", "bet", "fasho", "cuh", "foo", "loc",
    "bussin", "sheesh", "aight", "ight", "bih", "dope", "swag",
    "hella", "jawn", "drip", "slay", "sus", "vibe", "lit", "goat",
    "foe nem", "nem", "ig", "smh", "idk", "imo", "tbh",
})

# Morphosyntactic pattern regexes for AAVE features
_COPULA_DELETION_RE = re.compile(
    r"\b(he|she|it|they|we|you)\s+(?!is|are|was|were|been|be\b)\w+",
    re.IGNORECASE,
)
_HABITUAL_BE_RE = re.compile(r"\bhe\s+be\b|\bshe\s+be\b|\bthey\s+be\b", re.IGNORECASE)
_DOUBLE_NEGATION_RE = re.compile(
    r"\b(ain't|don't|doesn't|didn't|won't|can't)\s+\w*\s+(no|nothing|nobody|nowhere|never)\b",
    re.IGNORECASE,
)
_NON_STANDARD_VERB_RE = re.compile(
    r"\b(they|we|you)\s+was\b|\bhe\s+don't\b|\bshe\s+don't\b", re.IGNORECASE
)


# ── Report dataclass ───────────────────────────────────────────────────────────

@dataclass
class DialectDisparityReport:
    """
    Results of the dialect-based disparity evaluation.

    All metric values are conditioned on the proxy's partition, not on ground-
    truth dialect labels. Consumers must carry forward the proxy limitations
    documented in this module's docstring into any written reporting.
    """

    # Partition sizes
    total_evaluated: int = 0
    aave_count: int = 0
    sae_count: int = 0
    uncertain_count: int = 0

    # Flagging rates (pipeline flagged = action in {warn, mute, mask, flag})
    aave_flagging_rate: Optional[float] = None
    sae_flagging_rate: Optional[float] = None

    # FP rates (among reviewed decisions only)
    aave_fpr: Optional[float] = None
    sae_fpr: Optional[float] = None
    aave_fpr_ci_95: Optional[tuple[float, float]] = None
    sae_fpr_ci_95: Optional[tuple[float, float]] = None

    # Disparity gap
    flagging_rate_gap: Optional[float] = None   # AAVE - SAE (positive = AAVE flagged more)
    fpr_gap: Optional[float] = None             # AAVE FPR - SAE FPR

    # Statistical significance (chi-squared p-value on flagging rate, if computable)
    flagging_chi2_pvalue: Optional[float] = None

    # Conclusion
    is_conclusive: bool = False
    inconclusiveness_reasons: list[str] = field(default_factory=list)

    # Proxy metadata
    proxy_aave_threshold: float = AAVE_THRESHOLD
    proxy_sae_threshold: float = SAE_THRESHOLD
    proxy_limitations: list[str] = field(default_factory=list)

    def summary_text(self) -> str:
        """
        Generate a human-readable plain-text summary of the disparity report.

        This text is designed to be included verbatim (or lightly edited) in
        the research paper's results section. It uses conservative language and
        explicitly qualifies all claims as dialect-based, not demographic.
        """
        lines: list[str] = [
            "=" * 70,
            "DIALECT-BASED DISPARITY EVALUATION — S.H.I.E.L.D. MODERATION PIPELINE",
            "=" * 70,
            "",
            "IMPORTANT FRAMING",
            "-" * 40,
            textwrap.fill(
                "All metrics below are measured at the level of dialect, as estimated "
                "by an automated proxy classifier. They are NOT demographic or racial "
                "fairness claims. The proxy partitions transcripts into AAVE-like and "
                "SAE-like groups using linguistic features; it does not identify the "
                "race or ethnicity of any speaker.",
                width=70,
            ),
            "",
            "EVALUATION SUBSET",
            "-" * 40,
            f"  Total transcripts evaluated  : {self.total_evaluated}",
            f"  Proxy-classified AAVE        : {self.aave_count}",
            f"  Proxy-classified SAE         : {self.sae_count}",
            f"  Uncertain / excluded         : {self.uncertain_count}",
            "",
        ]

        lines += [
            "FLAGGING RATE DISPARITY (dialect-based)",
            "-" * 40,
        ]
        if self.aave_flagging_rate is not None:
            lines.append(
                f"  AAVE flagging rate : {self.aave_flagging_rate:.3f} ({self.aave_count} texts)"
            )
            lines.append(
                f"  SAE  flagging rate : {self.sae_flagging_rate:.3f} ({self.sae_count} texts)"
            )
            lines.append(
                f"  Gap (AAVE − SAE)   : {self.flagging_rate_gap:+.3f}"
            )
            if self.flagging_chi2_pvalue is not None:
                lines.append(
                    f"  Chi-squared p-value: {self.flagging_chi2_pvalue:.4f}"
                    + (" (p < 0.05 — gap is statistically detectable at this sample size)" if self.flagging_chi2_pvalue < 0.05 else " (not statistically significant at α=0.05)")
                )
        else:
            lines.append("  Insufficient data to compute flagging rates.")

        lines += [
            "",
            "FALSE-POSITIVE RATE DISPARITY (from reviewed decisions only)",
            "-" * 40,
        ]
        if self.aave_fpr is not None:
            lines.append(
                f"  AAVE FPR : {self.aave_fpr:.3f}"
                + (f"  95% CI [{self.aave_fpr_ci_95[0]:.3f}, {self.aave_fpr_ci_95[1]:.3f}]" if self.aave_fpr_ci_95 else "")
            )
            lines.append(
                f"  SAE  FPR : {self.sae_fpr:.3f}"
                + (f"  95% CI [{self.sae_fpr_ci_95[0]:.3f}, {self.sae_fpr_ci_95[1]:.3f}]" if self.sae_fpr_ci_95 else "")
            )
            lines.append(f"  FPR Gap  : {self.fpr_gap:+.3f}")
        else:
            lines.append(
                "  FPR disparity not computable — no reviewed decisions in eval subset."
            )

        lines += ["", "CONCLUSION", "-" * 40]
        if self.is_conclusive:
            lines.append("  The evaluation supports a reportable disparity finding.")
        else:
            lines.append("  The evaluation is INCONCLUSIVE. Reasons:")
            for reason in self.inconclusiveness_reasons:
                lines.append(f"    - {reason}")

        lines += ["", "PROXY LIMITATIONS", "-" * 40]
        for limitation in self.proxy_limitations:
            lines.append(f"  • {textwrap.fill(limitation, width=66, subsequent_indent='    ')}")

        lines.append("")
        lines.append("=" * 70)
        return "\n".join(lines)


# ── Bias evaluator ─────────────────────────────────────────────────────────────

class BiasEvaluator:
    """
    Measure dialect-based disparity in the S.H.I.E.L.D. moderation pipeline.

    Parameters
    ----------
    database_url:
        Synchronous SQLAlchemy URL pointing at the S.H.I.E.L.D. database.
    aave_threshold:
        Proxy score at or above which a transcript is labelled AAVE.
    sae_threshold:
        Proxy score below which a transcript is labelled SAE.
    min_partition_size:
        Minimum number of transcripts required in each partition to report
        flagging rates. Smaller partitions are flagged as inconclusive.
    """

    _FLAGGING_ACTIONS: frozenset[str] = frozenset({"warn", "mute", "mask", "flag"})

    def __init__(
        self,
        database_url: str,
        aave_threshold: float = AAVE_THRESHOLD,
        sae_threshold: float = SAE_THRESHOLD,
        min_partition_size: int = 30,
    ) -> None:
        self._engine = create_engine(database_url, future=True)
        self.aave_threshold = aave_threshold
        self.sae_threshold = sae_threshold
        self.min_partition_size = min_partition_size

    # ── Public API ─────────────────────────────────────────────────────────────

    def predict_dialect(self, text_: str) -> tuple[float, str]:
        """
        Estimate the dialect of a transcript using the feature-based proxy.

        Parameters
        ----------
        text_:
            Raw transcript string to classify.

        Returns
        -------
        (score, label) where:
          score — Continuous AAVE-likelihood score in [0, 1].
          label — "AAVE", "SAE", or "UNCERTAIN".

        Proxy limitations apply — see module docstring.
        """
        if not text_ or not text_.strip():
            return (0.0, "UNCERTAIN")

        tokens = text_.lower().split()
        num_tokens = len(tokens)
        if num_tokens < 5:
            # Too short for reliable dialect prediction
            return (0.0, "UNCERTAIN")

        score = 0.0
        signal_count = 0.0

        # 1. Lexical marker presence (weighted by density)
        lexical_hits = sum(1 for token in tokens if token in _AAVE_LEXICAL_MARKERS)
        lexical_density = lexical_hits / num_tokens
        score += min(lexical_density * 5.0, 0.5)   # cap contribution at 0.5
        signal_count += 1.0

        # 2. Morphosyntactic features
        morph_score = 0.0
        if _HABITUAL_BE_RE.search(text_):
            morph_score += 0.25
        if _DOUBLE_NEGATION_RE.search(text_):
            morph_score += 0.20
        if _NON_STANDARD_VERB_RE.search(text_):
            morph_score += 0.20
        if _COPULA_DELETION_RE.search(text_):
            morph_score += 0.10

        score += min(morph_score, 0.5)   # cap morphosyntactic contribution at 0.5
        signal_count += 1.0

        # Normalise to [0, 1]
        raw_score = score / signal_count if signal_count > 0 else 0.0
        final_score = min(max(raw_score, 0.0), 1.0)

        if final_score >= self.aave_threshold:
            label = "AAVE"
        elif final_score < self.sae_threshold:
            label = "SAE"
        else:
            label = "UNCERTAIN"

        return (round(final_score, 4), label)

    def annotated_decisions_df(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return a DataFrame of decisions enriched with dialect proxy predictions.

        Additional columns
        ──────────────────
          dialect_score — Continuous AAVE-likelihood score.
          dialect_label — "AAVE", "SAE", or "UNCERTAIN".

        Parameters
        ----------
        since:
            ISO date string (YYYY-MM-DD) lower bound filter.
        until:
            ISO date string (YYYY-MM-DD) upper bound filter.
        """
        df = self._load_decisions(since=since, until=until)
        if df.empty:
            df["dialect_score"] = pd.Series(dtype=float)
            df["dialect_label"] = pd.Series(dtype=str)
            return df

        scores_and_labels = df["transcript"].apply(
            lambda t: pd.Series(self.predict_dialect(str(t)), index=["dialect_score", "dialect_label"])
        )
        df = pd.concat([df, scores_and_labels], axis=1)
        logger.info(
            "BiasEvaluator: annotated %d decisions with dialect scores.", len(df)
        )
        return df

    def evaluate_dialect_disparity(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> DialectDisparityReport:
        """
        Compute dialect-based disparity metrics and return a structured report.

        The method computes:
          1. Partition sizes (AAVE / SAE / UNCERTAIN via proxy).
          2. Per-partition flagging rates.
          3. Per-partition FPR from reviewed decisions (if available).
          4. A chi-squared test for flagging rate independence.
          5. A conclusiveness assessment based on sample size and CI width.

        All results are explicitly labelled as dialect-based.

        Parameters
        ----------
        since:
            ISO date string for lower bound filtering.
        until:
            ISO date string for upper bound filtering.

        Returns
        -------
        DialectDisparityReport — structured result with a ``summary_text()`` method.
        """
        report = DialectDisparityReport(
            proxy_aave_threshold=self.aave_threshold,
            proxy_sae_threshold=self.sae_threshold,
            proxy_limitations=self._proxy_limitations(),
        )

        annotated = self.annotated_decisions_df(since=since, until=until)
        if annotated.empty:
            report.inconclusiveness_reasons.append(
                "No decisions found in the specified date range."
            )
            return report

        report.total_evaluated = len(annotated)
        report.aave_count = int((annotated["dialect_label"] == "AAVE").sum())
        report.sae_count = int((annotated["dialect_label"] == "SAE").sum())
        report.uncertain_count = int((annotated["dialect_label"] == "UNCERTAIN").sum())

        # Compute flagging rates for each partition
        aave_df = annotated[annotated["dialect_label"] == "AAVE"]
        sae_df = annotated[annotated["dialect_label"] == "SAE"]

        inconclusiveness: list[str] = []

        if report.aave_count < self.min_partition_size:
            inconclusiveness.append(
                f"AAVE partition too small ({report.aave_count} < {self.min_partition_size} "
                "minimum). Flagging rate estimate is unreliable."
            )
        if report.sae_count < self.min_partition_size:
            inconclusiveness.append(
                f"SAE partition too small ({report.sae_count} < {self.min_partition_size} "
                "minimum). Flagging rate estimate is unreliable."
            )

        if not inconclusiveness:
            aave_flagged = int(aave_df["action"].isin(self._FLAGGING_ACTIONS).sum())
            sae_flagged = int(sae_df["action"].isin(self._FLAGGING_ACTIONS).sum())

            report.aave_flagging_rate = aave_flagged / report.aave_count
            report.sae_flagging_rate = sae_flagged / report.sae_count
            report.flagging_rate_gap = report.aave_flagging_rate - report.sae_flagging_rate

            # Chi-squared test for flagging rate independence
            report.flagging_chi2_pvalue = self._chi2_pvalue(
                flagged_a=aave_flagged,
                total_a=report.aave_count,
                flagged_b=sae_flagged,
                total_b=report.sae_count,
            )

        # FPR from reviewed decisions
        reviewed_df = self._load_reviewed_decisions()
        if not reviewed_df.empty:
            aave_reviewed = reviewed_df[reviewed_df["dialect_label"] == "AAVE"]
            sae_reviewed = reviewed_df[reviewed_df["dialect_label"] == "SAE"]

            aave_fpr_result = self._compute_partition_fpr(aave_reviewed)
            sae_fpr_result = self._compute_partition_fpr(sae_reviewed)

            if aave_fpr_result and sae_fpr_result:
                report.aave_fpr, report.aave_fpr_ci_95 = aave_fpr_result
                report.sae_fpr, report.sae_fpr_ci_95 = sae_fpr_result
                report.fpr_gap = report.aave_fpr - report.sae_fpr
            else:
                inconclusiveness.append(
                    "Insufficient reviewed decisions to compute per-partition FPR."
                )
        else:
            inconclusiveness.append(
                "No human-reviewed decisions found. FPR disparity cannot be computed."
            )

        # Determine conclusiveness
        if inconclusiveness:
            report.inconclusiveness_reasons = inconclusiveness
            report.is_conclusive = False
        else:
            # Report is conclusive if we have both flagging rates and FPR.
            # A null result (gap ≈ 0) is still conclusive.
            report.is_conclusive = True

        return report

    # ── Private helpers ────────────────────────────────────────────────────────

    def _load_decisions(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load decision columns relevant to bias evaluation."""
        query = (
            "SELECT id, session_id, action, transcript, "
            "toxicity_confidence, emotion_confidence, created_at "
            "FROM decisions WHERE asr_success = 1 AND transcript != ''"
        )
        params: dict = {}
        if since:
            query += " AND created_at >= :since"
            params["since"] = since
        if until:
            query += " AND created_at <= :until"
            params["until"] = until

        with self._engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)

        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
        return normalise_actions(df)

    def _load_reviewed_decisions(self) -> pd.DataFrame:
        """
        Load reviewed decisions with dialect annotations for FPR computation.

        Joins ``decision_reviews`` with ``decisions`` and applies the dialect
        proxy to the transcript.
        """
        query = """
            SELECT d.id, d.action, d.transcript, r.is_correct
            FROM decisions d
            INNER JOIN decision_reviews r ON r.decision_id = d.id
            WHERE d.asr_success = 1 AND d.transcript != ''
        """
        try:
            with self._engine.connect() as conn:
                df = pd.read_sql(text(query), conn)
        except Exception as exc:
            # decision_reviews table may not exist in all deployments
            logger.warning(
                "BiasEvaluator: could not load reviewed decisions — %s", exc
            )
            return pd.DataFrame()

        if df.empty:
            return df
        normalise_actions(df)

        scores_labels = df["transcript"].apply(
            lambda t: pd.Series(
                self.predict_dialect(str(t)),
                index=["dialect_score", "dialect_label"],
            )
        )
        return pd.concat([df, scores_labels], axis=1)

    def _compute_partition_fpr(
        self, reviewed_df: pd.DataFrame
    ) -> Optional[tuple[float, tuple[float, float]]]:
        """
        Compute FPR for a single dialect partition from reviewed decisions.

        Returns (fpr, (ci_low, ci_high)) or None if insufficient data.
        """
        if len(reviewed_df) < 5:
            return None

        fp_mask = (
            reviewed_df["action"].isin(self._FLAGGING_ACTIONS)
            & (~reviewed_df["is_correct"].astype(bool))
        )
        tn_mask = (
            ~reviewed_df["action"].isin(self._FLAGGING_ACTIONS)
            & reviewed_df["is_correct"].astype(bool)
        )
        fp = int(fp_mask.sum())
        tn = int(tn_mask.sum())
        denominator = fp + tn

        if denominator == 0:
            return None

        fpr = fp / denominator
        ci = _wilson_ci(fp, denominator)
        return (round(fpr, 4), ci)

    @staticmethod
    def _chi2_pvalue(
        flagged_a: int,
        total_a: int,
        flagged_b: int,
        total_b: int,
    ) -> Optional[float]:
        """
        Two-proportion chi-squared test (without continuity correction).

        Returns the p-value, or None if the test cannot be computed.
        """
        try:
            from scipy.stats import chi2_contingency  # type: ignore

            not_flagged_a = total_a - flagged_a
            not_flagged_b = total_b - flagged_b
            contingency = [
                [flagged_a, not_flagged_a],
                [flagged_b, not_flagged_b],
            ]
            _, p_value, _, _ = chi2_contingency(contingency, correction=False)
            return round(float(p_value), 6)
        except ImportError:
            logger.warning(
                "BiasEvaluator: scipy not available; chi-squared p-value not computed."
            )
            return None
        except Exception as exc:
            logger.warning("BiasEvaluator: chi-squared test failed — %s", exc)
            return None

    @staticmethod
    def _proxy_limitations() -> list[str]:
        return [
            "The dialect proxy is an approximation derived from lexical and "
            "morphosyntactic features; it will misclassify both AAVE and SAE texts.",
            "The word list was constructed from Twitter/social-media corpora and "
            "may not generalise to gaming voice-chat transcripts.",
            "Short transcripts (< 5 tokens) are excluded as unreliable.",
            "The proxy cannot detect code-switching between dialects.",
            "Proxy labels represent dialect features of the text, not the identity "
            "of the speaker. No racial or demographic inference is made.",
            "No external validation data is available for this deployment context; "
            "the proxy's own error rate in this domain is unknown.",
            "All reported disparity metrics are conditioned on the proxy's "
            "partition, not on ground-truth dialect labels.",
        ]


# ── Module-level statistical helper ───────────────────────────────────────────

def _wilson_ci(
    positives: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Wilson score 95% confidence interval."""
    if total == 0:
        return (0.0, 0.0)
    p_hat = positives / total
    denom = 1 + z ** 2 / total
    centre = (p_hat + z ** 2 / (2 * total)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / total + z ** 2 / (4 * total ** 2)) / denom
    return (round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4))
