"""
Tests for the spoken-toxicity fine-tune (train_toxicity.py) and model variants.

Data helpers run on tiny temporary files. Tests that need the real exported
weights skip when they are Git LFS pointers.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shield_models.inference.artifacts import EXPORTED_DIR, ModelUnavailableError, is_real_weights
from shield_models.training.train_toxicity import (
    DataUnavailableError,
    ToxicityTrainer,
    asr_normalise,
    best_threshold,
    binary_metrics,
    load_jigsaw,
    load_mutox,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASED = EXPORTED_DIR / "toxicity_model.onnx"
SPOKEN_META = EXPORTED_DIR / "toxicity_spoken_meta.json"

_MUTOX_ROWS = [
    ("a1", "eng", "train", "You are an idiot!", 1),
    ("a2", "eng", "train", "Nice weather today.", 0),
    ("a3", "spa", "train", "hola", 0),
    ("a4", "eng", "dev", "Shut up.", 1),
    ("a5", "eng", "devtest", "Frozen test row.", 0),
    ("a6", "eng", "devtest", "Another test row.", 1),
    ("a7", "eng", "train", "", 0),
]


@pytest.fixture()
def mutox_tsv(tmp_path):
    path = tmp_path / "mutox.tsv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["id", "lang", "partition", "audio_file_transcript", "label"])
        writer.writerows(_MUTOX_ROWS)
    return path


@pytest.fixture()
def jigsaw_manifest(tmp_path):
    path = tmp_path / "jigsaw_manifest.json"
    records = [
        {"sample_id": f"j{i}", "source": "jigsaw", "text": f"comment {i}", "shield_label": i % 2,
         "split": "train" if i < 20 else "test"}
        for i in range(30)
    ]
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


# ── Data ──────────────────────────────────────────────────────────────────────

def test_load_mutox_filters_language_partition_and_empty_text(mutox_tsv):
    rows = load_mutox(mutox_tsv, ["train"])
    assert [(r.text, r.label, r.source) for r in rows] == [
        ("You are an idiot!", 1, "mutox"), ("Nice weather today.", 0, "mutox"),
    ]


def test_load_mutox_refuses_frozen_test_partition(mutox_tsv):
    with pytest.raises(ValueError, match="frozen test set"):
        load_mutox(mutox_tsv, ["train", "devtest"])
    rows = load_mutox(mutox_tsv, ["devtest"], allow_test=True, ids=["a6", "a5"])
    assert [r.text for r in rows] == ["Another test row.", "Frozen test row."]
    with pytest.raises(ValueError, match="not found"):
        load_mutox(mutox_tsv, ["devtest"], allow_test=True, ids=["a1"])


def test_load_jigsaw_split_and_seeded_sample(jigsaw_manifest):
    assert len(load_jigsaw(jigsaw_manifest, "test")) == 10
    sample = load_jigsaw(jigsaw_manifest, "train", limit=5, seed=1)
    assert len(sample) == 5 and sample == load_jigsaw(jigsaw_manifest, "train", limit=5, seed=1)
    assert all(r.source == "jigsaw" for r in sample)


def test_missing_data_raises_before_loading_model(tmp_path):
    trainer = ToxicityTrainer(mutox_tsv=tmp_path / "none.tsv", out_dir=tmp_path)
    with pytest.raises(DataUnavailableError):
        trainer.train()
    assert list(tmp_path.iterdir()) == []


def test_cli_without_data_exits_2(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "shield_models.training.train_toxicity",
         "--mutox", str(tmp_path / "none.tsv"), "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2
    assert "not found" in proc.stderr


def test_asr_normalise_matches_whisper_style():
    assert asr_normalise("Locag, I'm tired of your BULLSHIT.") == "locag i m tired of your bullshit"


def test_trainer_batches_cover_all_samples(mutox_tsv, jigsaw_manifest):
    import random

    trainer = ToxicityTrainer(mutox_tsv=mutox_tsv, jigsaw_manifest=jigsaw_manifest)
    trainer.cfg.batch_size, trainer.cfg.asr_aug_prob = 4, 1.0
    samples = load_mutox(mutox_tsv, ["train"]) + load_jigsaw(jigsaw_manifest, "train")
    batches = trainer._batches(samples, random.Random(0))
    flat = [x for b in batches for x in b]
    assert len(flat) == len(samples) and all(len(b) <= 4 for b in batches)
    assert ("you are an idiot", 1) in flat  # MuTox text ASR-normalised at prob 1.0
    assert ("comment 3", 1) in flat          # Jigsaw text unchanged


# ── Metrics ───────────────────────────────────────────────────────────────────

def test_binary_metrics():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["accuracy"] == pytest.approx(0.6)
    assert binary_metrics([0, 0], [0, 0])["f1"] == 0.0


def test_best_threshold_picks_separating_point():
    t, f1 = best_threshold([0, 0, 1, 1], [0.1, 0.3, 0.35, 0.9])
    assert f1 == 1.0 and 0.3 < t <= 0.35


# ── Model ─────────────────────────────────────────────────────────────────────

def test_fold_threshold_moves_decision_point():
    torch = pytest.importorskip("torch")
    from shield_models.training.train_toxicity import ToxicityClassifier, fold_threshold

    torch.manual_seed(0)
    model = ToxicityClassifier().eval()
    ids = torch.randint(1000, 2000, (3, 8))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        before = model(ids, mask)
    fold_threshold(model, 0.3)
    with torch.no_grad():
        after = model(ids, mask)
    diff_before, diff_after = before[:, 1] - before[:, 0], after[:, 1] - after[:, 0]
    assert torch.allclose(diff_after, diff_before - math.log(0.3 / 0.7), atol=1e-5)
    with pytest.raises(ValueError):
        fold_threshold(model, 1.0)


@pytest.mark.skipif(not is_real_weights(RELEASED), reason="toxicity_model.onnx is a Git LFS pointer")
def test_released_onnx_round_trips_to_pytorch():
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from transformers import AutoTokenizer

    from shield_models.model_cache import resolve_tokenizer
    from shield_models.training.train_toxicity import load_released_onnx

    try:
        tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer("distilbert-base-uncased"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {exc}")
    model = load_released_onnx(RELEASED)
    enc = tokenizer(["you are an idiot", "have a nice day"], return_tensors="np",
                    padding="max_length", max_length=128)
    session = ort.InferenceSession(str(RELEASED), providers=["CPUExecutionProvider"])
    for i in range(2):
        onnx_logits = session.run(None, {"input_ids": enc["input_ids"][i:i + 1].astype(np.int64),
                                         "attention_mask": enc["attention_mask"][i:i + 1].astype(np.int64)})[0]
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(enc["input_ids"][i:i + 1]),
                                 torch.from_numpy(enc["attention_mask"][i:i + 1])).numpy()
        np.testing.assert_allclose(torch_logits, onnx_logits, atol=1e-4)


# ── Variants ──────────────────────────────────────────────────────────────────

def test_unknown_variant_rejected():
    from shield_models.inference.toxicity_inference import ToxicityInference

    with pytest.raises(ValueError, match="Unknown toxicity model variant"):
        ToxicityInference(variant="nope")


@pytest.mark.parametrize("variant,prefix", [("spoken", "toxicity_spoken"), ("jigsaw", "toxicity_model")])
def test_variant_selects_its_weights(variant, prefix):
    from shield_models.inference.toxicity_inference import ToxicityInference

    try:
        engine = ToxicityInference(variant=variant)
    except ModelUnavailableError as exc:
        pytest.skip(f"{variant} model unavailable: {exc}")
    assert engine.model_path.name.startswith(prefix)


def test_spoken_meta_records_provenance_and_no_test_data():
    if not SPOKEN_META.exists():
        pytest.skip("toxicity_spoken_meta.json not exported")
    meta = json.loads(SPOKEN_META.read_text(encoding="utf-8"))
    assert "devtest" in meta["data"]["never_used"]
    assert 0.0 < meta["folded_threshold"] < 1.0
    for name, info in meta["files"].items():
        path = EXPORTED_DIR / name
        if is_real_weights(path):
            assert path.stat().st_size == info["bytes"]


# ── Evaluation ────────────────────────────────────────────────────────────────

def test_threshold_free_metrics():
    from shield_models.benchmarks.evaluate_toxicity import average_precision, report, roc_auc

    y = [0, 0, 1, 1]
    assert roc_auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert roc_auc(y, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert average_precision(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx((1 + 2 / 3) / 2)
    out = report(y, np.array([0.1, 0.6, 0.55, 0.9]))
    assert out["offensive@0.5"]["confusion_matrix"] == [[1, 1], [0, 2]]
    assert out["toxic@0.7"]["confusion_matrix"] == [[2, 0], [1, 1]]
