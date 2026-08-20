"""
test_audio_pipeline.py
======================
Unit tests for S.H.I.E.L.D. audio preprocessing and feature extraction.

Tests are deliberately written to be runnable without the heavyweight librosa/
soundfile dependencies by using numpy-generated synthetic waveforms.

Run with:
    python -m pytest shield_models/tests/test_audio_pipeline.py -v
"""

import numpy as np
import pytest

# ─── Audio preprocessing tests ────────────────────────────────────────────────


class TestAudioPreprocessor:
    """Tests for AudioPreprocessor."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.audio_preprocessing import (
            AudioPreprocessor,
            TARGET_SAMPLE_RATE,
            TARGET_DURATION,
        )
        self.AudioPreprocessor = AudioPreprocessor
        self.TARGET_SAMPLE_RATE = TARGET_SAMPLE_RATE
        self.TARGET_DURATION = TARGET_DURATION
        # trim_silence=False so these tests run without librosa installed
        self.pp = AudioPreprocessor(sample_rate=16_000, duration=3.0, trim_silence=False)

    def _make_sine(
        self, duration: float = 3.0, freq: float = 440.0, sr: int = 16_000
    ) -> np.ndarray:
        """Generate a simple sine wave."""
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)

    # ── normalize ─────────────────────────────────────────────────────────────

    def test_normalize_clips_to_unit_range(self):
        """Peak normalization should clip the waveform to [-1, 1]."""
        audio = self._make_sine() * 5.0  # Scale beyond [-1, 1]
        normalized = self.pp._normalize(audio)
        assert np.max(np.abs(normalized)) <= 1.0 + 1e-6

    def test_normalize_zero_signal(self):
        """Normalizing all-zero signal should return all-zero without division errors."""
        audio = np.zeros(16_000, dtype=np.float32)
        normalized = self.pp._normalize(audio)
        assert np.all(normalized == 0.0)

    # ── pad_or_truncate ───────────────────────────────────────────────────────

    def test_truncate_to_target_length(self):
        """Long audio should be truncated to target length."""
        long_audio = self._make_sine(duration=5.0)  # 5 seconds
        result = self.pp._pad_or_truncate(long_audio)
        assert len(result) == self.pp._target_len

    def test_pad_short_audio(self):
        """Short audio should be zero-padded to target length."""
        short_audio = self._make_sine(duration=1.0)  # 1 second
        result = self.pp._pad_or_truncate(short_audio)
        assert len(result) == self.pp._target_len
        # Padded region should be zeros
        n_actual = int(1.0 * 16_000)
        assert np.all(result[n_actual:] == 0.0)

    def test_exact_length_unchanged(self):
        """Audio with exactly target length should be returned unchanged."""
        exact_audio = self._make_sine(duration=3.0)
        result = self.pp._pad_or_truncate(exact_audio)
        assert len(result) == self.pp._target_len

    # ── preprocess pipeline ───────────────────────────────────────────────────

    def test_preprocess_returns_correct_shape(self):
        """preprocess() (normalize + pad/truncate, no librosa needed) always returns target length."""
        # self.pp is constructed with trim_silence=False — pure numpy path
        for duration in [1.0, 2.5, 3.0, 4.5]:
            audio = self._make_sine(duration=duration)
            out = self.pp.preprocess(audio)
            assert len(out) == self.pp._target_len, (
                f"Expected {self.pp._target_len} samples for duration={duration}, "
                f"got {len(out)}"
            )

    def test_preprocess_full_pipeline_requires_librosa(self):
        """Full pipeline with trim_silence=True requires librosa (skipped if absent)."""
        librosa = pytest.importorskip("librosa", reason="librosa not installed")
        from shield_models.preprocessing.audio_preprocessing import AudioPreprocessor
        pp_full = AudioPreprocessor(sample_rate=16_000, duration=3.0, trim_silence=True)
        audio = self._make_sine(duration=2.0)
        out = pp_full.preprocess(audio)
        assert len(out) == pp_full._target_len

    # ── augmentations (numpy-only, no librosa) ────────────────────────────────

    def test_add_noise_shape_preserved(self):
        """Noise injection should preserve the waveform shape."""
        audio = self._make_sine()
        padded = self.pp._pad_or_truncate(audio)
        noisy = self.pp._add_noise(padded, snr_db=20.0)
        assert noisy.shape == padded.shape

    def test_add_noise_actually_changes_signal(self):
        """Noise injection should modify the waveform."""
        audio = self._make_sine()
        padded = self.pp._pad_or_truncate(audio)
        noisy = self.pp._add_noise(padded, snr_db=5.0)  # Low SNR = lots of noise
        assert not np.allclose(padded, noisy)

    def test_volume_perturbation_positive_gain(self):
        """Positive gain should amplify the signal."""
        audio = self._make_sine()
        padded = self.pp._pad_or_truncate(audio)
        louder = self.pp._volume_perturbation(padded, gain_db=6.0)
        # Energy should be higher
        assert np.mean(louder ** 2) > np.mean(padded ** 2)

    def test_volume_perturbation_negative_gain(self):
        """Negative gain should attenuate the signal."""
        audio = self._make_sine()
        padded = self.pp._pad_or_truncate(audio)
        quieter = self.pp._volume_perturbation(padded, gain_db=-6.0)
        assert np.mean(quieter ** 2) < np.mean(padded ** 2)

    def test_preprocess_output_dtype(self):
        """Preprocessed output should be float32 (numpy-only path, trim_silence=False)."""
        audio = self._make_sine()
        out = self.pp.preprocess(audio)  # trim_silence=False in fixture
        assert out.dtype == np.float32

    # ── target length edge cases ──────────────────────────────────────────────

    def test_target_length_computed_correctly(self):
        """_target_len should equal sample_rate * duration."""
        pp = self.AudioPreprocessor(sample_rate=16_000, duration=4.0)
        assert pp._target_len == 64_000

    def test_custom_duration(self):
        pp = self.AudioPreprocessor(sample_rate=16_000, duration=2.0)
        audio = self._make_sine(duration=5.0)
        out = pp._pad_or_truncate(audio)
        assert len(out) == 32_000


# ─── Feature extractor tests ──────────────────────────────────────────────────


class TestFeatureExtractor:
    """Tests for FeatureExtractor (no librosa required for shape calculations)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from shield_models.preprocessing.feature_extractor import FeatureExtractor
        self.FeatureExtractor = FeatureExtractor
        self.extractor = FeatureExtractor(
            sample_rate=16_000,
            n_mfcc=13,
            n_mels=128,
            n_chroma=12,
            hop_length=512,
            n_fft=2048,
            include_delta=True,
            include_delta2=True,
        )

    # ── MFCC depth ────────────────────────────────────────────────────────────

    def test_mfcc_depth_all_three(self):
        """With delta and delta-delta, MFCC depth should be n_mfcc * 3."""
        extractor = self.FeatureExtractor(
            n_mfcc=13, include_delta=True, include_delta2=True
        )
        assert extractor.mfcc_depth == 39

    def test_mfcc_depth_static_only(self):
        """Without deltas, MFCC depth should equal n_mfcc."""
        extractor = self.FeatureExtractor(
            n_mfcc=13, include_delta=False, include_delta2=False
        )
        assert extractor.mfcc_depth == 13

    def test_mfcc_depth_with_one_delta(self):
        """With only first-order delta, MFCC depth should be n_mfcc * 2."""
        extractor = self.FeatureExtractor(
            n_mfcc=13, include_delta=True, include_delta2=False
        )
        assert extractor.mfcc_depth == 26

    def test_mfcc_delta2_without_delta1_raises(self):
        """Constructing with include_delta2=True but include_delta=False must raise ValueError."""
        with pytest.raises(ValueError, match="include_delta2=True requires include_delta=True"):
            self.FeatureExtractor(
                n_mfcc=13, include_delta=False, include_delta2=True
            )

    # ── expected_shape ────────────────────────────────────────────────────────

    def test_expected_shape_mfcc(self):
        """expected_shape for MFCC should use librosa center=True convention.

        librosa pads by n_fft//2 on each side (center=True default), giving:
            n_frames = 1 + audio_length // hop_length
        """
        audio_length = 48_000
        n_frames_expected = 1 + audio_length // 512  # librosa center=True formula
        shape = self.extractor.expected_shape("mfcc", audio_length)
        assert shape == (39, n_frames_expected)

    def test_expected_shape_mel(self):
        """expected_shape for Mel should return (128, n_frames) using center=True formula."""
        audio_length = 48_000
        n_frames_expected = 1 + audio_length // 512
        shape = self.extractor.expected_shape("mel", audio_length)
        assert shape == (128, n_frames_expected)

    def test_expected_shape_chroma(self):
        """expected_shape for Chroma should return (12, n_frames) using center=True formula."""
        audio_length = 48_000
        n_frames_expected = 1 + audio_length // 512
        shape = self.extractor.expected_shape("chroma", audio_length)
        assert shape == (12, n_frames_expected)

    def test_expected_shape_standard_3s_clip(self):
        """Verify shape for a standard 3-second 16 kHz clip (48 000 samples)."""
        # 3s @ 16 kHz = 48 000 samples; hop=512 → 1 + 48000 // 512 = 94 frames
        shape_mfcc = self.extractor.expected_shape("mfcc", 48_000)
        shape_mel  = self.extractor.expected_shape("mel",  48_000)
        shape_chr  = self.extractor.expected_shape("chroma", 48_000)
        assert shape_mfcc[1] == shape_mel[1] == shape_chr[1], "All features must share the same time axis"

    # ── audio_id ──────────────────────────────────────────────────────────────

    def test_audio_id_is_string(self):
        """audio_id should return a non-empty string."""
        from shield_models.preprocessing.feature_extractor import FeatureExtractor
        aid = FeatureExtractor.audio_id("some/path/audio.wav")
        assert isinstance(aid, str)
        assert len(aid) > 0

    def test_audio_id_deterministic(self):
        """audio_id should return the same result for the same path."""
        from shield_models.preprocessing.feature_extractor import FeatureExtractor
        path = "datasets/raw/ravdess/Actor_01/03-01-01-01-01-01-01.wav"
        assert FeatureExtractor.audio_id(path) == FeatureExtractor.audio_id(path)

    def test_audio_id_different_paths(self):
        """Different paths should produce different IDs."""
        from shield_models.preprocessing.feature_extractor import FeatureExtractor
        id1 = FeatureExtractor.audio_id("datasets/raw/ravdess/file_a.wav")
        id2 = FeatureExtractor.audio_id("datasets/raw/tess/file_b.wav")
        assert id1 != id2

    # ── is_cached ─────────────────────────────────────────────────────────────

    def test_is_cached_returns_false_for_nonexistent(self, tmp_path):
        """is_cached() should return False when no file exists."""
        extractor = self.FeatureExtractor(features_root=tmp_path)
        assert not extractor.is_cached("mfcc", "nonexistent_sample")

    def test_is_cached_returns_true_after_save(self, tmp_path):
        """is_cached() should return True after saving a feature file."""
        extractor = self.FeatureExtractor(features_root=tmp_path)
        dummy = np.ones((39, 94), dtype=np.float32)
        extractor.save_feature(dummy, "mfcc", "test_sample")
        assert extractor.is_cached("mfcc", "test_sample")

    def test_save_and_load_feature(self, tmp_path):
        """Saved feature should be identical when loaded back."""
        extractor = self.FeatureExtractor(features_root=tmp_path)
        original = np.random.rand(39, 94).astype(np.float32)
        extractor.save_feature(original, "mfcc", "roundtrip_test")
        loaded = extractor.load_feature("mfcc", "roundtrip_test")
        np.testing.assert_array_equal(original, loaded)
