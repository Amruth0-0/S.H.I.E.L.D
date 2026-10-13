"""
Tests for the rebuilt toxicity classifier tooling (Phase 2).

Everything runs offline: the ONNX tests build a tiny randomly initialised DistilBERT with a
toy vocabulary, so no pretrained weights are downloaded.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from shield_models.toxicity.augment_asr_noise import ASRNoiseAugmenter, HOMOPHONES
from shield_models.toxicity.build_corpus import assign_splits, deduplicate
from shield_models.toxicity.data_sources import binarize_jigsaw, load_davidson
from shield_models.toxicity.metrics import (
    calibrated_probability,
    classification_report,
    expected_calibration_error,
    fit_platt,
    tune_threshold,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("onnxruntime")

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "you", "are", "an", "idiot", "hello", "how", "today",
         "shut", "up", "nice", "weather", "i", "hate", "the", "meeting"]


# ── ASR noise augmentation ────────────────────────────────────────────────────


class TestASRNoiseAugmenter:
    def test_normalize_lowercases_strips_punctuation_and_expands_chat_speak(self):
        assert ASRNoiseAugmenter().normalize("U are SO dumb, lol!!") == "you are so dumb"

    def test_same_seed_is_reproducible(self):
        text = "you are such an idiot and i hate this meeting"
        assert ASRNoiseAugmenter(seed=1).augment(text) == ASRNoiseAugmenter(seed=1).augment(text)

    def test_output_has_no_punctuation(self):
        out = ASRNoiseAugmenter(seed=3).augment_batch(["Hey! What's up? You're late..."] * 20)
        assert all(not any(c in s for c in "!?.,") for s in out)

    def test_homophones_never_erase_toxic_words(self):
        toxic_words = {"hate", "idiot", "stupid", "kill", "die", "dead", "fucking", "bitch", "shit"}
        assert not toxic_words & set(HOMOPHONES)


# ── Labels and corpus ─────────────────────────────────────────────────────────


class TestLabels:
    def test_jigsaw_binary_columns(self):
        df = pd.DataFrame({"toxic": [0, 0, 1], "insult": [0, 1, 0], "threat": [0, 0, 0]})
        assert binarize_jigsaw(df).tolist() == [0, 1, 1]

    def test_jigsaw_continuous_target_uses_half(self):
        df = pd.DataFrame({"target": [0.1, 0.5, 0.49, 0.9]})
        assert binarize_jigsaw(df).tolist() == [0, 1, 0, 1]

    def test_davidson_hate_and_offensive_are_toxic(self, tmp_path):
        path = tmp_path / "labeled_data.csv"
        pd.DataFrame({"tweet": ["a", "b", "c"], "class": [0, 1, 2]}).to_csv(path, index=False)
        assert load_davidson(path)["label"].tolist() == [1, 1, 0]


class TestCorpus:
    def test_dedup_prefers_non_jigsaw_and_drops_conflicts(self):
        df = pd.DataFrame({
            "text": ["same text", "same text", "conflict", "conflict", "unique"],
            "label": [1, 1, 0, 1, 0],
            "source": ["jigsaw", "davidson", "olid", "jigsaw", "jigsaw"],
            "split": ["train", "unassigned", "unassigned", "train", "test"],
        })
        out = deduplicate(df)
        assert sorted(out["text"]) == ["same text", "unique"]
        assert out.loc[out["text"] == "same text", "source"].item() == "davidson"

    def test_assign_splits_keeps_official_splits_and_stratifies(self):
        df = pd.DataFrame({"text": [f"t{i}" for i in range(100)], "label": [i % 2 for i in range(100)],
                           "source": "davidson", "split": ["unassigned"] * 98 + ["test", "test"]})
        out = assign_splits(df, seed=0)
        assert (out["split"] != "unassigned").all()
        assert out.loc[98:, "split"].tolist() == ["test", "test"]
        assert out[out["split"] == "train"]["label"].mean() == pytest.approx(0.5, abs=0.05)


# ── Metrics and calibration ───────────────────────────────────────────────────


class TestMetrics:
    def test_classification_report_counts(self):
        r = classification_report([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], threshold=0.5)
        assert r["confusion_matrix"] == [[1, 1], [1, 1]]
        assert r["accuracy"] == 0.5 and r["false_positive_rate"] == 0.5

    def test_platt_recovers_known_parameters(self):
        rng = np.random.default_rng(0)
        margin = rng.normal(0, 3, 20000)
        labels = rng.random(20000) < 1 / (1 + np.exp(-(0.5 * margin - 1.0)))
        logits = np.stack([np.zeros_like(margin), margin], axis=1)
        params = fit_platt(labels.astype(int), logits)
        assert params["a"] == pytest.approx(0.5, abs=0.05)
        assert params["b"] == pytest.approx(-1.0, abs=0.1)
        assert expected_calibration_error(labels, calibrated_probability(logits, params)) < 0.02

    def test_threshold_respects_fpr_cap(self):
        rng = np.random.default_rng(1)
        labels = np.r_[np.zeros(500), np.ones(500)].astype(int)
        probs = np.clip(np.r_[rng.normal(0.3, 0.15, 500), rng.normal(0.7, 0.15, 500)], 0, 1)
        result = tune_threshold(labels, probs, max_fpr=0.05)
        assert result["fpr_constraint_met"]
        assert result["report"]["false_positive_rate"] <= 0.05


# ── ONNX runtime (tiny offline model) ─────────────────────────────────────────


@pytest.fixture(scope="module")
def tiny_export(tmp_path_factory):
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification

    from shield_models.toxicity.export_onnx import export_fp32, quantize_int8

    root = tmp_path_factory.mktemp("tiny")
    ckpt, export_dir = root / "ckpt", root / "exported"
    ckpt.mkdir()
    export_dir.mkdir()
    (ckpt / "vocab.txt").write_text("\n".join(VOCAB))
    tokenizer = BertTokenizerFast(vocab_file=str(ckpt / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(ckpt)
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=len(VOCAB), dim=32, hidden_dim=64, n_layers=1, n_heads=2,
                              max_position_embeddings=64)
    DistilBertForSequenceClassification(config).save_pretrained(ckpt)
    export_fp32(ckpt, export_dir / "toxicity_model.onnx", opset=17)
    quantize_int8(export_dir / "toxicity_model.onnx", export_dir / "toxicity_model_int8.onnx")
    tokenizer.save_pretrained(export_dir / "toxicity_tokenizer")
    (export_dir / "toxicity_config.json").write_text(json.dumps(
        {"max_length": 32, "censor_threshold": 0.6, "calibration": {"method": "platt", "a": 1.0, "b": 0.0}}))
    return export_dir


class TestToxicityInference:
    def test_contract_keys_and_types(self, tiny_export):
        from shield_models.toxicity.phase2_inference import ToxicityInference

        engine = ToxicityInference(model_path=tiny_export / "toxicity_model_int8.onnx")
        result = engine.predict("You are an idiot!")
        assert set(result) == {"toxicity_score", "censor_flag", "label", "latency_ms"}
        assert 0.0 <= result["toxicity_score"] <= 1.0
        assert result["censor_flag"] == (result["toxicity_score"] >= 0.6)
        assert result["label"] in ("toxic", "non_toxic")

    def test_empty_text_scores_zero(self, tiny_export):
        from shield_models.toxicity.phase2_inference import ToxicityInference

        engine = ToxicityInference(model_path=tiny_export / "toxicity_model_int8.onnx")
        assert engine.predict("   ")["toxicity_score"] == 0.0

    def test_batch_matches_single(self, tiny_export):
        from shield_models.toxicity.phase2_inference import ToxicityInference

        engine = ToxicityInference(model_path=tiny_export / "toxicity_model.onnx")
        texts = ["hello how are you today", "shut up you idiot", "nice weather"]
        batch = engine.predict_proba(texts)
        single = [engine.predict_proba([t])[0] for t in texts]
        np.testing.assert_allclose(batch, single, atol=1e-4)

    def test_int8_close_to_fp32(self, tiny_export):
        from shield_models.toxicity.phase2_inference import ToxicityInference

        texts = ["hello how are you today", "i hate the meeting", "you are an idiot"]
        fp32 = ToxicityInference(model_path=tiny_export / "toxicity_model.onnx").predict_proba(texts)
        int8 = ToxicityInference(model_path=tiny_export / "toxicity_model_int8.onnx").predict_proba(texts)
        np.testing.assert_allclose(fp32, int8, atol=0.05)

    def test_lfs_pointer_raises_clear_error(self, tmp_path):
        from shield_models.toxicity.phase2_inference import ToxicityInference, ToxicityModelUnavailable

        pointer = tmp_path / "toxicity_model_int8.onnx"
        pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
        with pytest.raises(ToxicityModelUnavailable, match="git lfs pull"):
            ToxicityInference(model_path=pointer)


# ── Live-style set freezing ───────────────────────────────────────────────────


class TestFreezeLiveSet:
    @pytest.fixture
    def live_dir(self, tmp_path, monkeypatch):
        from shield_models.live_eval import freeze_live_set as fls

        (tmp_path / "recordings").mkdir()
        (tmp_path / "annotations").mkdir()
        (tmp_path / "recordings" / "c1.wav").write_bytes(b"RIFF fake audio")
        pd.DataFrame([{"clip_id": "c1", "audio_file": "c1.wav", "speaker_ids": "S01", "n_speakers": 1,
                       "accents": "indian_english", "noise_condition": "quiet", "mic": "laptop",
                       "speech_style": "scripted", "transcript_gt": "shut up you idiot", "toxic_label": 1,
                       "annotator": "A1", "notes": ""}]).to_csv(tmp_path / "annotations" / "clips.csv", index=False)
        pd.DataFrame([{"speaker_id": "S01", "accent": "indian_english", "first_language": "kannada",
                       "consent_form_id": "CF-1", "consent_date": "2026-10-14", "consent_scope": "record"}]
                     ).to_csv(tmp_path / "annotations" / "speakers.csv", index=False)
        for name, value in {"LIVE_DIR": tmp_path, "RECORDINGS_DIR": tmp_path / "recordings",
                            "CLIPS_CSV": tmp_path / "annotations" / "clips.csv",
                            "SPEAKERS_CSV": tmp_path / "annotations" / "speakers.csv",
                            "MANIFEST_PATH": tmp_path / "FROZEN_MANIFEST.json",
                            "TRAINING_CORPUS_DIR": tmp_path / "no_corpus"}.items():
            monkeypatch.setattr(fls, name, value)
        return tmp_path, fls

    def test_freeze_then_verify_then_detect_change(self, live_dir):
        root, fls = live_dir
        manifest = fls.freeze()
        assert manifest["n_clips"] == 1 and manifest["n_toxic"] == 1
        assert fls.load_live_set()["toxic_label"].tolist() == [1]
        (root / "recordings" / "c1.wav").write_bytes(b"edited")
        with pytest.raises(fls.LiveSetError, match="changed"):
            fls.verify()

    def test_refuses_speaker_without_consent(self, live_dir):
        root, fls = live_dir
        (root / "annotations" / "speakers.csv").write_text(
            "speaker_id,accent,first_language,consent_form_id,consent_date,consent_scope\nS01,x,y,,,\n")
        with pytest.raises(fls.LiveSetError, match="consent"):
            fls.freeze()

    def test_unfrozen_set_cannot_be_evaluated(self, live_dir):
        _, fls = live_dir
        with pytest.raises(fls.LiveSetError, match="not frozen"):
            fls.load_live_set()
