"""
Tests for the binary SER aggression gate (decisions.md D24): the actor-disjoint
CREMA-D train/val split, the two-class head in ``train_ser --binary``, the
live-trigger replay on two outputs and the ``binary`` runtime variant.

Synthetic fixtures only (tone WAVs, a tiny random wav2vec2); nothing is downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from shield_models.preprocessing import ser_datasets as sd
from shield_models.ser import live_trigger as lt

sf = pytest.importorskip("soundfile")
pytest.importorskip("torch")
pytest.importorskip("transformers")

from shield_models.tests.test_ser_reproducibility import _tiny_backbone, _tone, corpus  # noqa: E402,F401

EXPORTED = Path(__file__).resolve().parents[1] / "exported"
CREMA_EMOS = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "FEA": 4, "DIS": 5}


def _cremad_dir(root: Path, actors, sentences=("DFA", "IEO")) -> Path:
    d = root / "cremad_x"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for a in actors:
        for s in sentences:
            for e, k in CREMA_EMOS.items():
                sf.write(d / f"{a}_{s}_{e}_XX.wav", _tone(k, 16_000, 0.6, rng), 16_000)
    return d


# ─── CREMA-D split ────────────────────────────────────────────────────────────

def test_cremad_split_is_actor_disjoint_and_deterministic(tmp_path):
    d = _cremad_dir(tmp_path, range(1001, 1009))
    clips = sd.build_cremad_split([d], tmp_path, excluded={"crema1050"}, val_actors=3)
    by_split = {s: {c.speaker for c in clips if c.split == s} for s in ("train", "val")}
    assert len(by_split["val"]) == 3 and len(by_split["train"]) == 5
    assert not by_split["val"] & by_split["train"]
    assert clips == sd.build_cremad_split([d], tmp_path, excluded=set(), val_actors=3)
    assert {c.corpus for c in clips} == {"cremad"}


def test_cremad_split_refuses_live_test_speakers(tmp_path):
    d = _cremad_dir(tmp_path, (1001, 1002, 1003))
    with pytest.raises(ValueError, match="frozen live test set"):
        sd.build_cremad_split([d], tmp_path, excluded={"crema1002"}, val_actors=1)


def test_cremad_split_lists_a_file_once_across_folders(tmp_path):
    a = _cremad_dir(tmp_path / "a", (1001, 1002))
    b = _cremad_dir(tmp_path / "b", (1001, 1002, 1003))
    clips = sd.build_cremad_split([a, b], tmp_path, excluded=set(), val_actors=1)
    names = [Path(c.path).name for c in clips]
    assert len(names) == len(set(names)) == 3 * 2 * len(CREMA_EMOS)
    assert all(c.path.startswith("a/") for c in clips if c.speaker in ("crema1001", "crema1002"))


# ─── Training ─────────────────────────────────────────────────────────────────

def test_to_binary_maps_angry_disgust_fearful_to_one():
    from shield_models.training.train_ser import balanced_accuracy, to_binary

    y = np.array([sd.LABELS.index(e) for e in sd.LABELS])
    assert to_binary(y).tolist() == [int(e in ("angry", "fearful", "disgust")) for e in sd.LABELS]
    assert balanced_accuracy(np.array([1, 1, 1, 1]), np.array([1, 0, 0, 0])) == 0.5


def test_binary_recipe_combines_manifests_and_exports_two_outputs(corpus, tmp_path):
    from shield_models.training.train_ser import BINARY_LABELS, SERTrainConfig, SERTrainer

    root, manifest = corpus
    d = _cremad_dir(root, (1001, 1002, 1003))
    cremad = sd.write_manifest(sd.build_cremad_split([d], root, set(), val_actors=1),
                               tmp_path / "cremad.csv")
    cfg = SERTrainConfig(manifest=[str(manifest), str(cremad)], binary=True, data_root=str(root),
                         out_dir=str(tmp_path / "run"), epochs=2, patience=2, batch_size=16,
                         aug_copies=1, threads=1, features_dir=str(tmp_path / "feats"))
    res = SERTrainer(cfg).train(backbone=_tiny_backbone())
    out = Path(res["out_dir"])

    # one feature cache per manifest, so a corpus is embedded once across runs
    assert len([p for p in (tmp_path / "feats").iterdir() if p.name.startswith("clean_x1_")]) == 4
    meta = json.loads((out / "ser_w2v_meta.json").read_text())
    assert meta["labels"] == list(BINARY_LABELS)
    assert meta["trigger_labels"] == ["aggressive"]
    assert meta["output"]["shape"] == [1, 2]
    assert set(res["test"]["clean"]) >= {"acc", "balanced_acc"}
    assert not (out / "thresholds.json").exists()  # 7-class calibration is skipped

    from shield_models.inference.ser_inference import SERInference
    ser = SERInference(model_path=out / "ser_w2v_full_int8.onnx", meta_path=out / "ser_w2v_meta.json")
    pred = ser.predict(np.random.default_rng(0).standard_normal(8000).astype(np.float32) * 0.1)
    assert ser.trigger_labels == ("aggressive",)
    assert pred["trigger_emotion"] == "aggressive"
    assert pred["trigger_score"] == pred["scores"]["aggressive"]
    assert set(pred["scores"]) == set(BINARY_LABELS)


# ─── Live-trigger replay ──────────────────────────────────────────────────────

def test_two_output_rule_scores_p_aggressive():
    probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.45, 0.55]])
    assert lt.trigger_columns(2) == [1]
    assert lt.chunk_triggers(probs, lt.Rule("single", 0.6)).tolist() == [False, True, False]
    assert lt.chunk_triggers(probs, lt.Rule("mean", 0.6, n=2)).tolist() == [False, False, True]


def test_stream_logits_keeps_the_head_width():
    class Two:
        def logits(self, audio):
            return np.array([0.0, 1.0])

    audio = np.random.default_rng(0).standard_normal(16_000).astype(np.float32) * 0.1
    _, speech, out = lt.stream_logits(Two(), audio, [1.5])
    assert out["1.5"].shape == (len(speech), 2)


def test_shipped_binary_meta_matches_the_runtime_contract():
    meta_path = EXPORTED / "ser_w2v_binary_meta.json"
    if not meta_path.exists():
        pytest.skip("binary SER head not exported")
    meta = json.loads(meta_path.read_text())
    assert meta["labels"] == ["non_aggressive", "aggressive"]
    assert meta["trigger_labels"] == ["aggressive"]
    assert meta["anger_threshold_condition"] == "degraded" and meta["temperature"]["degraded"] == 1.0
    assert 0.0 < meta["anger_threshold"] < 1.0


def test_missing_cremad_files_skips_live_speakers_and_present_files():
    files = ["AudioWAV/1001_DFA_ANG_XX.wav", "AudioWAV/1002_DFA_ANG_XX.wav",
             "AudioWAV/1003_DFA_ANG_XX.wav", "AudioWAV/1003_DFA_XYZ_XX.wav", ""]
    assert sd.missing_cremad_files(files, excluded={"crema1002"},
                                   present=["x/1001_DFA_ANG_XX.wav"]) == ["1003_DFA_ANG_XX.wav"]


def test_feature_extraction_resumes_identically_after_interruption(corpus, tmp_path, monkeypatch):
    """A reboot mid-extraction must not change the features (checkpointed RNG state)."""
    import torch

    from shield_models.training import train_ser
    from shield_models.training.train_ser import SERTrainConfig, SERTrainer

    root, manifest = corpus
    clips = sd.read_manifest(manifest, split="train")
    trainer = SERTrainer(SERTrainConfig(manifest=str(manifest), data_root=str(root), crop_copies=2))
    backbone = _tiny_backbone()
    ref_x, ref_y = trainer._features(backbone, clips, "crop", 2, tmp_path / "ref")

    class Interrupt(torch.nn.Module):
        def __init__(self, inner, fail_at):
            super().__init__()
            self.inner, self.calls, self.fail_at = inner, 0, fail_at

        def forward(self, x):
            self.calls += 1
            if self.calls == self.fail_at:
                raise KeyboardInterrupt
            return self.inner(x)

    monkeypatch.setattr(train_ser, "CHECKPOINT_CLIPS", 3)
    with pytest.raises(KeyboardInterrupt):
        trainer._features(Interrupt(backbone, fail_at=15), clips, "crop", 2, tmp_path / "run")
    assert list((tmp_path / "run").glob("*.partial.npz"))
    x, y = trainer._features(backbone, clips, "crop", 2, tmp_path / "run")
    np.testing.assert_array_equal(y, ref_y)
    np.testing.assert_allclose(x, ref_x, atol=1e-6)
    assert not list((tmp_path / "run").glob("*.partial.npz"))


def test_shipped_binary_variant_loads_and_scores_p_aggressive():
    from shield_models.inference.artifacts import ModelUnavailableError
    from shield_models.inference.ser_inference import SERInference

    try:
        ser = SERInference(variant="binary")
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    assert ser.model_path.name == "ser_w2v_binary_full_int8.onnx"
    assert ser.trigger_threshold == pytest.approx(0.85) and ser.temperature == 1.0
    pred = ser.predict(np.random.default_rng(0).standard_normal(16_000).astype(np.float32) * 0.1)
    assert pred["trigger_emotion"] == "aggressive"
    assert pred["trigger_flag"] == (pred["trigger_score"] >= 0.85)
