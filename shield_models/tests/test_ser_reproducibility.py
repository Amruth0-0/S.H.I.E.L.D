"""
Tests for the reproducible SER v2 recipe: dataset manifests, augmentation,
calibration, short-window evaluation, model rebuild and export.

Only synthetic fixtures are used (tone WAVs named like RAVDESS/TESS files and
a tiny randomly initialised wav2vec2); no corpus or Hub download is needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from shield_models.preprocessing import ser_augment, ser_datasets
from shield_models.preprocessing.ser_datasets import (
    LABELS,
    Clip,
    build_manifest,
    check_disjoint,
    parse_ravdess,
    parse_tess,
    read_manifest,
    write_manifest,
)
from shield_models.ser import calibrate_thresholds as cal
from shield_models.ser import evaluation as ev
from shield_models.ser.eval_windows import cut_windows

sf = pytest.importorskip("soundfile")

EXPORTED = Path(__file__).resolve().parents[1] / "exported"
RAVDESS_CODES = {"01": 0, "03": 1, "04": 2, "05": 3, "06": 4, "07": 5, "08": 6}
TESS_EMOS = {"neutral": 0, "happy": 1, "sad": 2, "angry": 3, "fear": 4, "disgust": 5, "ps": 6}


def _tone(label_idx: int, sr: int, seconds: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * (150 + 90 * label_idx) * t)
            + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """RAVDESS actors 1 (test), 5 (val), 2/3 (train) + TESS with 4 words."""
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    for actor in (1, 2, 3, 5):
        d = root / "ravdess" / f"Actor_{actor:02d}"
        d.mkdir(parents=True)
        for code, k in RAVDESS_CODES.items():
            sf.write(d / f"03-01-{code}-01-01-01-{actor:02d}.wav", _tone(k, 48_000, 0.4, rng), 48_000)
    (root / "ravdess" / "mock_ravdess_1_01_0000.wav").write_bytes(b"")  # must be skipped
    tess = root / "tess"
    tess.mkdir()
    for spk in ("OAF", "YAF"):
        for word in ("back", "bar", "base", "bath"):
            for emo, k in TESS_EMOS.items():
                sf.write(tess / f"{spk}_{word}_{emo}.wav", _tone(k, 24_414, 0.4, rng), 24_414)
    clips = build_manifest(root / "ravdess", tess, root)
    manifest = write_manifest(clips, root / "ser_manifest.csv")
    return root, manifest


# ─── Dataset preparation ──────────────────────────────────────────────────────

def test_parse_ravdess_maps_calm_to_neutral_and_skips_song():
    assert parse_ravdess("03-01-02-01-01-01-12.wav") == {"speaker": "ravdess_12", "label": "neutral"}
    assert parse_ravdess("03-01-06-02-02-02-07.wav")["label"] == "fearful"
    assert parse_ravdess("03-02-05-01-01-01-12.wav") is None   # song channel
    assert parse_ravdess("01-01-05-01-01-01-12.wav") is None   # video modality
    assert parse_ravdess("mock_ravdess_1_01_0000.wav") is None


def test_parse_tess_maps_ps_and_fear():
    assert parse_tess("OAF_back_ps.wav") == {"speaker": "tess_OAF", "label": "surprised", "word": "back"}
    assert parse_tess("YAF_youth_fear.wav")["label"] == "fearful"
    assert parse_tess("XYZ_back_angry.wav") is None


def test_manifest_splits_are_speaker_and_word_disjoint(corpus):
    root, manifest = corpus
    clips = read_manifest(manifest)
    check_disjoint(clips)
    split_of = {c.speaker: c.split for c in clips if c.corpus == "ravdess"}
    assert split_of == {"ravdess_01": "test", "ravdess_02": "train", "ravdess_03": "train", "ravdess_05": "val"}
    words = {}
    for c in clips:
        if c.corpus == "tess":
            words.setdefault(Path(c.path).stem.split("_")[1], set()).add(c.split)
    assert all(len(s) == 1 for s in words.values())
    assert {s.pop() for s in words.values()} == {"train", "val", "test"}
    assert not any("mock_" in c.path for c in clips)
    assert {c.label for c in clips} == set(LABELS)


def test_manifest_is_deterministic(corpus):
    root, manifest = corpus
    again = build_manifest(root / "ravdess", root / "tess", root)
    assert again == read_manifest(manifest)


def test_check_disjoint_rejects_leak():
    clips = [Clip("a.wav", "ravdess", "ravdess_02", "angry", "train"),
             Clip("b.wav", "ravdess", "ravdess_02", "sad", "val")]
    with pytest.raises(ValueError):
        check_disjoint(clips)


def test_load_audio_resamples_to_16k(corpus):
    root, manifest = corpus
    clip = read_manifest(manifest)[0]
    audio = ser_datasets.load_audio(root / clip.path)
    assert audio.dtype == np.float32 and abs(len(audio) - 6_400) <= 2


# ─── Augmentation ─────────────────────────────────────────────────────────────

def test_white_noise_hits_requested_snr():
    rng = np.random.default_rng(1)
    x = _tone(2, 16_000, 2.0, rng)
    y = ser_augment.add_white_noise(x, 10.0, rng)
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(snr - 10.0) < 0.3


def test_conditions_are_deterministic_and_bounded():
    x = _tone(3, 16_000, 1.0, np.random.default_rng(2))
    a = ser_augment.apply_condition(x, "both", np.random.default_rng(5))
    b = ser_augment.apply_condition(x, "both", np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    mic = ser_augment.cheap_mic(x)
    assert np.max(np.abs(mic)) <= np.max(np.abs(x)) + 1e-6
    with pytest.raises(ValueError):
        ser_augment.apply_condition(x, "reverb", np.random.default_rng(0))


# ─── Calibration ──────────────────────────────────────────────────────────────

def test_fit_temperature_recovers_known_temperature():
    rng = np.random.default_rng(0)
    true_logits = rng.standard_normal((4000, 7)) * 2.0
    labels = np.array([rng.choice(7, p=p) for p in ev.softmax(true_logits)])
    t = ev.fit_temperature(true_logits * 2.5, labels)
    assert t == pytest.approx(2.5, rel=0.1)


def test_choose_threshold_prefers_highest_near_optimal():
    scores = np.array([0.1, 0.2, 0.45, 0.5, 0.9, 0.95])
    truth = np.array([0, 0, 1, 1, 1, 1], dtype=bool)
    res = ev.choose_threshold(scores, truth)
    assert res["best_f1"] == 1.0
    assert res["threshold"] == 0.45   # 0.25..0.45 all give F1 = 1; highest wins


def test_calibrate_fixed_policy_keeps_degraded_at_one():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 7, 300)
    clean = rng.standard_normal((300, 7))
    clean[np.arange(300), labels] += 3.0
    res = cal.calibrate({"clean": clean, "degraded": clean * 0.5}, labels)
    assert res["temperature"]["degraded"] == 1.0
    assert res["temperature_fitted"]["degraded"] != 1.0
    assert 0.05 <= res["anger_threshold"] <= 0.95
    fit = cal.calibrate({"clean": clean, "degraded": clean * 0.5}, labels, "fit")
    assert fit["temperature"]["degraded"] == fit["temperature_fitted"]["degraded"]


def test_tuning_guard_refuses_test_split_and_live_eval():
    with pytest.raises(ValueError):
        ev.assert_tuning_split([], "test")
    with pytest.raises(ValueError):
        ev.assert_tuning_split([Clip("ravdess/a.wav", "ravdess", "ravdess_01", "angry", "test")], "val")
    with pytest.raises(ValueError):
        ev.assert_tuning_split([Clip("live_eval/clips/x.wav", "ravdess", "s", "angry", "val")], "val")


def test_write_thresholds_preserves_other_models_keys(tmp_path):
    out = tmp_path / "thresholds.json"
    out.write_text(json.dumps({"fusion_theta": 0.61, "toxicity_temperature": 0.9}))
    res = {"anger_threshold": 0.45, "temperature": {"clean": 0.6, "degraded": 1.0},
           "deploy_condition": "degraded"}
    cal.write_thresholds(res, out, {"split": "val"})
    data = json.loads(out.read_text())
    assert data["fusion_theta"] == 0.61 and data["toxicity_temperature"] == 0.9
    assert data["anger_threshold"] == 0.45 and data["ser_temperature"] == 1.0
    assert data["ser_calibration"]["split"] == "val"

    from shield_models.pipeline.thresholds import load_thresholds
    assert load_thresholds(out)["anger_threshold"] == 0.45


def test_subsample_is_stratified_and_deterministic(corpus):
    _, manifest = corpus
    clips = read_manifest(manifest)
    a, b = ev.subsample(clips, 40, seed=1), ev.subsample(clips, 40, seed=1)
    assert a == b and 30 <= len(a) <= 50
    assert {c.label for c in a} == set(LABELS)


# ─── Short windows ────────────────────────────────────────────────────────────

def test_cut_windows_half_overlap_and_energy_gate():
    sr = 16_000
    speech = _tone(1, sr, 2.0, np.random.default_rng(0))
    audio = np.concatenate([np.zeros(sr, np.float32), speech])   # 1 s silence + 2 s tone
    wins = cut_windows(audio, 0.5, gate_db=25.0)
    assert all(len(w) == sr // 2 for w in wins)
    assert len(wins) == 8   # silent windows dropped; 2 s tone → 7 full + 1 straddling window
    assert len(cut_windows(audio, "full")) == 1
    assert cut_windows(np.zeros(1000, np.float32), 0.5) == []


# ─── Model rebuild, export and the end-to-end recipe ──────────────────────────

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


def _tiny_backbone():
    from shield_models.ser.model import truncate_backbone

    torch.manual_seed(0)
    cfg = transformers.Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
    return truncate_backbone(transformers.Wav2Vec2Model(cfg), 3)


def test_truncated_backbone_equals_hidden_state_of_full_model():
    from shield_models.ser.model import normalize_waveform, truncate_backbone

    torch.manual_seed(0)
    cfg = transformers.Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=5, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
    full = transformers.Wav2Vec2Model(cfg).eval()
    x = normalize_waveform(torch.randn(1, 8000))
    with torch.no_grad():
        ref = full(x, output_hidden_states=True).hidden_states[3]
        got = truncate_backbone(full, 3)(x).last_hidden_state
    torch.testing.assert_close(got, ref)


def test_end_to_end_recipe_on_synthetic_corpus(corpus, tmp_path):
    from shield_models.training.train_ser import SERTrainConfig, SERTrainer

    root, manifest = corpus
    cfg = SERTrainConfig(manifest=str(manifest), data_root=str(root), out_dir=str(tmp_path / "run"),
                         epochs=3, patience=3, batch_size=16, aug_copies=1, threads=1)
    res = SERTrainer(cfg).train(backbone=_tiny_backbone())
    out = Path(res["out_dir"])

    import onnx
    graph = onnx.load(str(out / "ser_w2v_full.onnx")).graph
    shape = [d.dim_param or d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    assert graph.input[0].name == "audio" and shape == [1, "samples"]
    assert graph.output[0].name == "logits"
    names = {i.name for i in graph.initializer}
    assert {"mu", "sd", "head.net.0.weight", "head.net.8.bias"} <= names

    meta = json.loads((out / "ser_w2v_meta.json").read_text())
    shipped = json.loads((EXPORTED / "ser_w2v_meta.json").read_text())
    assert set(meta) == set(shipped)
    assert meta["labels"] == shipped["labels"] == list(LABELS)
    assert meta["anger_threshold_condition"] == "degraded"
    assert meta["temperature"]["degraded"] == 1.0

    thresholds = json.loads((out / "thresholds.json").read_text())
    assert thresholds["ser_calibration"]["split"] == "val"
    assert thresholds["anger_threshold"] == meta["anger_threshold"]
    assert res["export_max_abs_logit_diff"] < 1e-3
    assert set(res["test"]) == {"clean", "noise10", "mic", "both"}
    assert (out / "ser_w2v_full_int8.onnx").stat().st_size > 0

    from shield_models.inference.ser_inference import SERInference
    ser = SERInference(model_path=out / "ser_w2v_full_int8.onnx", meta_path=out / "ser_w2v_meta.json")
    pred = ser.predict(np.random.default_rng(0).standard_normal(8000).astype(np.float32) * 0.1)
    assert pred["emotion"] in LABELS


def test_rebuilt_model_matches_shipped_onnx(monkeypatch):
    """Public wav2vec2-base + the shipped head reproduces ser_w2v_full.onnx (needs LFS + HF cache)."""
    from shield_models.inference.artifacts import ModelUnavailableError, require_weights
    from shield_models.ser.export import verify_against
    from shield_models.ser.model import load_backbone

    try:
        shipped = require_weights(EXPORTED / "ser_w2v_full.onnx")
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        backbone = load_backbone()
    except OSError as exc:
        pytest.skip(f"wav2vec2-base not cached: {exc}")
    audio = np.random.default_rng(0).standard_normal(8000).astype(np.float32) * 0.1
    assert verify_against(shipped, backbone, audio) < 1e-3


def test_crop_variant_trains_on_short_windows(corpus, tmp_path):
    """crop_copies > 0 adds the 'crop' head, scored on live 0.5 s / 1 s validation windows."""
    from shield_models.training.train_ser import SERTrainConfig, SERTrainer

    root, manifest = corpus
    cfg = SERTrainConfig(manifest=str(manifest), data_root=str(root), out_dir=str(tmp_path / "run"),
                         epochs=2, patience=2, batch_size=16, aug_copies=1, threads=1,
                         crop_copies=2, variants=("crop",), features_dir=str(tmp_path / "feats"))
    res = SERTrainer(cfg).train(backbone=_tiny_backbone())
    assert res["final_model"] == "crop"
    assert set(res["comparison_table"]["crop"]) == {"val_clean", "val_both", "val_win0.5", "val_win1"}
    assert any(p.name.startswith("crop_x2_0.5-1_") for p in (tmp_path / "feats").iterdir())
    assert (Path(res["out_dir"]) / "ser_w2v_full_int8.onnx").stat().st_size > 0
