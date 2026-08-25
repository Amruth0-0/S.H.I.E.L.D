"""
test_text_pipeline.py
=====================
Unit tests for S.H.I.E.L.D. text preprocessing and tokenization.

Covers:
  - Text cleaning pipeline stages
  - Jigsaw unified toxicity label mapping
  - Unified toxicity schema correctness
  - Deduplication logic
  - Class weight computation
  - Emotion taxonomy mappings (RAVDESS + TESS only)

Run with:
    python -m pytest shield_models/tests/test_text_pipeline.py -v
"""

import pytest


# ─── TextPreprocessor tests ───────────────────────────────────────────────────


class TestTextPreprocessor:
    """Tests for TextPreprocessor cleaning pipeline."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.text_preprocessing import TextPreprocessor
        self.pp = TextPreprocessor()

    # ── clean() ───────────────────────────────────────────────────────────────

    def test_clean_removes_url_http(self):
        text = "Check this out http://example.com for more info."
        cleaned = self.pp.clean(text)
        assert "http" not in cleaned
        assert "example.com" not in cleaned

    def test_clean_removes_url_www(self):
        text = "Visit www.example.org for details."
        cleaned = self.pp.clean(text)
        assert "www" not in cleaned

    def test_clean_removes_mention(self):
        text = "Hey @johndoe, how are you?"
        cleaned = self.pp.clean(text)
        assert "@johndoe" not in cleaned

    def test_clean_strips_hashtag_symbol(self):
        text = "Loving this #community event."
        cleaned = self.pp.clean(text)
        assert "#" not in cleaned
        assert "community" in cleaned  # The word is preserved

    def test_clean_lowercases(self):
        text = "THIS IS ALL CAPS"
        cleaned = self.pp.clean(text)
        assert cleaned == cleaned.lower()

    def test_clean_normalizes_whitespace(self):
        text = "too   many    spaces    here"
        cleaned = self.pp.clean(text)
        assert "  " not in cleaned

    def test_clean_handles_empty_string(self):
        assert self.pp.clean("") == ""

    def test_clean_handles_none_type(self):
        """Non-string input should return empty string without crashing."""
        assert self.pp.clean(None) == ""  # type: ignore[arg-type]

    def test_clean_handles_integer_input(self):
        assert self.pp.clean(42) == ""  # type: ignore[arg-type]

    def test_clean_removes_emoji(self):
        text = "I love this! 😊🎉"
        cleaned = self.pp.clean(text)
        assert "😊" not in cleaned
        assert "🎉" not in cleaned

    def test_clean_emoji_replaced_with_token(self):
        text = "Great work! 🚀"
        cleaned = self.pp.clean(text)
        assert "emoji" in cleaned.lower()

    def test_clean_strips_punctuation(self):
        text = "Hello, world! This is a test... really?"
        cleaned = self.pp.clean(text)
        for char in [",", "!", "...", "?"]:
            assert char not in cleaned

    # ── is_valid() ────────────────────────────────────────────────────────────

    def test_valid_text_passes(self):
        assert self.pp.is_valid("This is a sentence.") is True

    def test_text_too_short_fails(self):
        assert self.pp.is_valid("ab") is False  # < 3 chars

    def test_empty_string_invalid(self):
        assert self.pp.is_valid("") is False

    def test_whitespace_only_invalid(self):
        assert self.pp.is_valid("   ") is False

    # ── clean_batch() ─────────────────────────────────────────────────────────

    def test_clean_batch_same_as_individual(self):
        texts = [
            "Hello @user! Check http://link.com",
            "SHOUT 😊 with hashtag #test",
        ]
        batch = self.pp.clean_batch(texts)
        individual = [self.pp.clean(t) for t in texts]
        assert batch == individual

    def test_clean_batch_empty_list(self):
        assert self.pp.clean_batch([]) == []


# ─── Jigsaw label mapping tests ───────────────────────────────────────────────


class TestJigsawLabelMapping:
    """Tests for the Jigsaw unified binary label mapping."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.text_preprocessing import (
            TextPreprocessor,
            JIGSAW_TOXIC_COLUMNS,
            UNIFIED_LABEL_SCHEMA,
        )
        self.pp = TextPreprocessor
        self.toxic_cols = JIGSAW_TOXIC_COLUMNS
        self.schema = UNIFIED_LABEL_SCHEMA

    def _make_row(self, **overrides):
        """Helper: return a clean Jigsaw row with all columns set to 0."""
        row = {col: 0 for col in self.toxic_cols}
        row.update(overrides)
        return row

    def test_all_zero_is_non_toxic(self):
        """A row with all 6 columns = 0 should map to 0 (non-toxic)."""
        assert self.pp.map_jigsaw_label(self._make_row()) == 0

    def test_toxic_column_is_toxic(self):
        assert self.pp.map_jigsaw_label(self._make_row(toxic=1)) == 1

    def test_severe_toxic_column_is_toxic(self):
        assert self.pp.map_jigsaw_label(self._make_row(severe_toxic=1)) == 1

    def test_obscene_column_is_toxic(self):
        assert self.pp.map_jigsaw_label(self._make_row(obscene=1)) == 1

    def test_threat_column_is_toxic(self):
        assert self.pp.map_jigsaw_label(self._make_row(threat=1)) == 1

    def test_insult_column_is_toxic(self):
        assert self.pp.map_jigsaw_label(self._make_row(insult=1)) == 1

    def test_identity_hate_column_is_toxic(self):
        assert self.pp.map_jigsaw_label(self._make_row(identity_hate=1)) == 1

    def test_multiple_columns_set_is_toxic(self):
        """Any combination of columns being 1 should result in toxic."""
        row = self._make_row(toxic=1, obscene=1, insult=1)
        assert self.pp.map_jigsaw_label(row) == 1

    def test_result_always_in_unified_schema(self):
        """map_jigsaw_label must always return a value in the unified schema."""
        valid_values = set(self.schema.values())
        for col in self.toxic_cols:
            mapped = self.pp.map_jigsaw_label(self._make_row(**{col: 1}))
            assert mapped in valid_values, (
                f"Column '{col}'=1 produced '{mapped}' which is not in schema"
            )

    def test_jigsaw_columns_list_complete(self):
        """JIGSAW_TOXIC_COLUMNS must contain exactly the 6 expected columns."""
        expected = {
            "toxic", "severe_toxic", "obscene",
            "threat", "insult", "identity_hate",
        }
        assert set(self.toxic_cols) == expected


# ─── Deduplication tests ──────────────────────────────────────────────────────


class TestDeduplication:
    """Tests for TextPreprocessor.deduplicate()."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.text_preprocessing import TextPreprocessor
        self.pp = TextPreprocessor

    def test_exact_dedup_removes_duplicates(self):
        texts = ["hello world", "foo bar", "hello world"]
        labels = [1, 0, 1]
        deduped_texts, deduped_labels = self.pp.deduplicate(texts, labels)
        assert len(deduped_texts) == 2
        assert len(deduped_labels) == 2

    def test_dedup_preserves_label_alignment(self):
        texts = ["toxic text", "clean text", "toxic text"]
        labels = [1, 0, 1]
        deduped_texts, deduped_labels = self.pp.deduplicate(texts, labels)
        # First occurrence of "toxic text" has label 1
        idx = deduped_texts.index("toxic text")
        assert deduped_labels[idx] == 1

    def test_dedup_no_duplicates_unchanged(self):
        texts = ["a", "b", "c"]
        labels = [0, 1, 0]
        deduped_texts, deduped_labels = self.pp.deduplicate(texts, labels)
        assert len(deduped_texts) == 3

    def test_dedup_empty_input(self):
        deduped_texts, deduped_labels = self.pp.deduplicate([], [])
        assert deduped_texts == []
        assert deduped_labels == []


# ─── Class weight tests ───────────────────────────────────────────────────────


class TestClassWeights:
    """Tests for TextPreprocessor.compute_class_weights()."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.text_preprocessing import TextPreprocessor
        self.pp = TextPreprocessor

    def test_balanced_classes_equal_weights(self):
        """Perfectly balanced binary dataset should yield equal weights."""
        labels = [0, 0, 0, 1, 1, 1]
        weights = self.pp.compute_class_weights(labels)
        assert abs(weights[0] - weights[1]) < 1e-6

    def test_imbalanced_minority_gets_higher_weight(self):
        """Minority class should receive a higher weight than majority class."""
        # 10 majority (0) vs 2 minority (1)
        labels = [0] * 10 + [1] * 2
        weights = self.pp.compute_class_weights(labels)
        assert weights[1] > weights[0]

    def test_all_classes_present(self):
        """All unique classes in labels should appear in the output."""
        labels = [0, 0, 1, 1, 2]
        weights = self.pp.compute_class_weights(labels)
        assert set(weights.keys()) == {0, 1, 2}

    def test_single_class_weight(self):
        """Single class should receive weight = 1.0."""
        labels = [0, 0, 0]
        weights = self.pp.compute_class_weights(labels)
        assert abs(weights[0] - 1.0) < 1e-6


# ─── Emotion taxonomy tests ───────────────────────────────────────────────────


class TestEmotionTaxonomy:
    """Tests for unified emotion label schema (RAVDESS + TESS only)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.text_preprocessing import (
            RAVDESS_EMOTION_MAP,
            TESS_EMOTION_MAP,
            SHIELD_EMOTION_LABELS,
            EMOTION_TO_INDEX,
        )
        self.ravdess = RAVDESS_EMOTION_MAP
        self.tess = TESS_EMOTION_MAP
        self.shield_labels = SHIELD_EMOTION_LABELS
        self.emotion_to_index = EMOTION_TO_INDEX

    def test_all_ravdess_emotions_in_shield_taxonomy(self):
        """Every RAVDESS emotion code must map to a valid S.H.I.E.L.D. label."""
        for code, shield_emotion in self.ravdess.items():
            assert shield_emotion in self.shield_labels, (
                f"RAVDESS code {code} → '{shield_emotion}' not in S.H.I.E.L.D. taxonomy"
            )

    def test_all_tess_emotions_in_shield_taxonomy(self):
        """Every TESS emotion code must map to a valid S.H.I.E.L.D. label."""
        for code, shield_emotion in self.tess.items():
            assert shield_emotion in self.shield_labels, (
                f"TESS code '{code}' → '{shield_emotion}' not in S.H.I.E.L.D. taxonomy"
            )

    def test_ravdess_calm_maps_to_neutral(self):
        """RAVDESS code 2 (calm) must map to neutral per the taxonomy specification."""
        assert self.ravdess[2] == "neutral"

    def test_tess_ps_maps_to_surprised(self):
        """TESS label 'ps' (pleasant surprise) must map to surprised."""
        assert self.tess["ps"] == "surprised"

    def test_tess_fear_maps_to_fearful(self):
        """TESS label 'fear' must map to fearful to match S.H.I.E.L.D. taxonomy."""
        assert self.tess["fear"] == "fearful"

    def test_emotion_to_index_length(self):
        """EMOTION_TO_INDEX should contain all 7 primary classes."""
        assert len(self.emotion_to_index) == 7

    def test_emotion_indices_are_contiguous(self):
        """Emotion indices should be 0-6 without gaps."""
        indices = set(self.emotion_to_index.values())
        assert indices == set(range(7))
