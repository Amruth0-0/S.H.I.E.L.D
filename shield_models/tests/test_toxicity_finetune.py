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
    FinetuneConfig,
    TextSample,
    ToxicityTrainer,
    asr_normalise,
    augment_training_set,
    best_threshold,
    binary_metrics,
    counterfactual_swaps,
    load_jigsaw,
    load_mutox,
    recall_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASED = EXPORTED_DIR / "toxicity_model.onnx"
SPOKEN_META = EXPORTED_DIR / "toxicity_spoken_meta.json"
SPOKEN_V2_META = EXPORTED_DIR / "toxicity_spoken_v2_meta.json"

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


def test_dynamic_export_matches_padded_logits(tmp_path):
    """spoken_v2 is exported with a symbolic sequence axis; unpadded input gives the padded logits."""
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from shield_models.training.train_toxicity import ToxicityClassifier, export_onnx

    torch.manual_seed(0)
    model = ToxicityClassifier().eval()
    path = tmp_path / "dyn.onnx"
    export_onnx(model, path, dynamic=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [isinstance(d, str) for d in session.get_inputs()[0].shape] == [True, True]

    ids = np.array([[101, 2017, 2024, 2019, 10041, 102]], dtype=np.int64)
    short = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0]
    padded_ids = np.zeros((1, 128), dtype=np.int64)
    padded_ids[0, :6] = ids
    padded_mask = (padded_ids != 0).astype(np.int64)
    padded = session.run(None, {"input_ids": padded_ids, "attention_mask": padded_mask})[0]
    np.testing.assert_allclose(short, padded, atol=1e-4)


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


@pytest.mark.parametrize("variant,prefix", [
    ("spoken", "toxicity_spoken_int8"), ("spoken_v2", "toxicity_spoken_v2"), ("jigsaw", "toxicity_model"),
])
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


def test_spoken_v2_meta_records_recall_recipe_and_no_test_data():
    if not SPOKEN_V2_META.exists():
        pytest.skip("toxicity_spoken_v2_meta.json not exported")
    meta = json.loads(SPOKEN_V2_META.read_text(encoding="utf-8"))
    assert "devtest" in meta["data"]["never_used"]
    assert meta["threshold_rule"] == "recall_at_precision"
    assert meta["config"]["output_stem"] == "toxicity_spoken_v2"
    assert meta["config"]["counterfactual_copies"] > 0 and meta["data"]["augmentation_counts"]["counterfactual"] > 0
    assert len(meta["data"]["mutox_tsv_sha256"]) == len(meta["data"]["jigsaw_manifest_sha256"]) == 64
    assert meta["validation"]["mutox_dev_both@t"]["precision"] >= meta["config"]["min_precision"]
    for name, info in meta["files"].items():
        path = EXPORTED_DIR / name
        if is_real_weights(path):
            assert path.stat().st_size == info["bytes"]


# ── Recall levers (spoken_v2) ─────────────────────────────────────────────────

def test_recall_threshold_is_lowest_point_meeting_precision():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [0.9, 0.6, 0.3, 0.7, 0.25, 0.2, 0.1, 0.1]
    # >= 0.31: 2 TP / 1 FP (R 0.67); 0.26-0.30: 3 TP / 1 FP (P 0.75, R 1.0); 0.21-0.25: P 0.6; 0.11-0.20: P 0.5
    # full recall from 0.30 down: the highest such threshold wins (fewest false positives)
    assert recall_threshold(y, p, min_precision=0.5) == (0.3, 1.0)
    assert recall_threshold(y, p, min_precision=0.7) == (0.3, 1.0)
    # a toxic score below the 0.75-precision region: recall 1.0 only at P 0.5
    y2, p2 = y + [1], p + [0.12]
    assert recall_threshold(y2, p2, min_precision=0.5) == (0.12, 1.0)
    assert recall_threshold(y2, p2, min_precision=0.7) == (0.3, 0.75)
    # unreachable precision falls back to the F1-best threshold, with a score <= 0
    t, score = recall_threshold([1, 0], [0.1, 0.9], min_precision=0.9)
    assert t == best_threshold([1, 0], [0.1, 0.9])[0] and score <= 0
    # a model that misses the floor never outranks one that meets it, whatever its recall
    y3, p3 = [1, 1, 1, 0, 0, 0, 0, 0], [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1]  # P <= 3/7 everywhere
    assert recall_threshold(y3, p3, 0.5)[1] < recall_threshold(y, p, 0.5)[1]
    assert recall_threshold(y3, p3, 0.5)[1] <= 0 < recall_threshold([1, 0], [0.9, 0.1], 0.5)[1]


def test_classification_loss_weighting_and_focal():
    import torch

    from shield_models.training.train_toxicity import classification_loss

    logits = torch.tensor([[2.0, -1.0], [0.5, 0.2], [-1.0, 1.5]])
    labels = torch.tensor([0, 1, 1])
    ce = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.isclose(classification_loss(logits, labels), ce)
    # weighting the (badly classified) toxic class up raises the mean loss
    assert classification_loss(logits, labels, toxic_weight=3.0) > ce
    # focal down-weights easy examples, so it is below cross-entropy
    assert classification_loss(logits, labels, focal_gamma=2.0) < ce


def test_counterfactual_swaps_replace_identity_terms_only():
    import random

    rng = random.Random(0)
    variants = counterfactual_swaps("I'm Muslim and my friend is gay.", 3, rng)
    assert len(variants) == 3 and len(set(variants)) == 3
    for v in variants:
        assert v.startswith("I'm ") and v.endswith(".") and "Muslim" not in v and " gay." not in v
    assert counterfactual_swaps("Have a nice day.", 3, rng) == []
    # ambiguous words swap only before a person noun
    assert counterfactual_swaps("the white wall is straight", 2, rng) == []
    assert all(not v.startswith("black") and v.endswith(" people live here")
               for v in counterfactual_swaps("black people live here", 2, rng))
    # ASR-style lowercase text stays lowercase
    assert all(v == v.lower() for v in counterfactual_swaps("my teacher is muslim", 2, rng))


def test_augment_training_set_oversamples_toxic_mutox_and_swaps_non_toxic_only():
    rows = [
        TextSample("you idiot", 1, "mutox"),
        TextSample("Muslim people are trash", 1, "mutox"),
        TextSample("my neighbour is Muslim", 0, "mutox"),
        TextSample("Gay rights march today", 0, "jigsaw"),
        TextSample("you moron", 1, "jigsaw"),
        TextSample("nice weather", 0, "mutox"),
    ]
    out, stats = augment_training_set(rows, toxic_oversample=3, counterfactual_copies=2, seed=1)
    assert out[:len(rows)] == rows
    extra = out[len(rows):]
    assert stats == {"base": 6, "toxic_oversampled": 4, "counterfactual": 4, "counterfactual_sources": 2}
    assert sum(s.text == "you idiot" for s in out) == 3 and sum(s.text == "you moron" for s in out) == 1
    swapped = [s for s in extra if s.label == 0]
    assert len(swapped) == 4 and {s.source for s in swapped} == {"mutox", "jigsaw"}
    # toxic rows are never term-swapped
    assert sum("people are trash" in s.text for s in out) == 3
    # defaults reproduce the Model 3 recipe: no augmentation
    assert augment_training_set(rows, 1, 0, 1)[0] == rows
    assert FinetuneConfig().counterfactual_copies == 0 and FinetuneConfig().threshold_rule == "f1"


def test_unknown_threshold_rule_rejected():
    with pytest.raises(ValueError, match="threshold_rule"):
        ToxicityTrainer(config=FinetuneConfig(threshold_rule="nope"))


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


def test_mid_epoch_checkpoint_resumes_to_identical_weights(mutox_tsv, jigsaw_manifest, tmp_path, monkeypatch):
    """A reboot inside an epoch resumes from the last step checkpoint and ends with the same weights."""
    torch = pytest.importorskip("torch")
    from transformers import AutoTokenizer

    from shield_models.model_cache import resolve_tokenizer
    from shield_models.training import train_toxicity as tt

    try:
        AutoTokenizer.from_pretrained(resolve_tokenizer("distilbert-base-uncased"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {exc}")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.EmbeddingBag(30522, 8)
            self.classifier = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(8, 2))
            self.fail_at, self.calls = None, 0

        def forward(self, ids, mask):
            if self.training:
                self.calls += 1
                if self.calls == self.fail_at:
                    raise KeyboardInterrupt
            return self.classifier(self.emb(ids, per_sample_weights=None))

    def run(work, fail_at=None):
        model = Tiny()
        model.fail_at = fail_at
        monkeypatch.setattr(tt, "load_released_onnx", lambda *_: model)
        trainer = tt.ToxicityTrainer(mutox_tsv=mutox_tsv, jigsaw_manifest=jigsaw_manifest,
                                     out_dir=tmp_path / "out", work_dir=work)
        trainer.cfg.batch_size, trainer.cfg.epochs, trainer.cfg.checkpoint_steps, trainer.cfg.lr = 4, 2, 2, 1e-2
        monkeypatch.setattr(trainer, "_export", lambda m, best: {k: v.clone() for k, v in m.state_dict().items()})
        return trainer.train()

    ref = run(tmp_path / "ref")
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "cut", fail_at=4)  # inside epoch 1, after the step-2 checkpoint
    state = torch.load(tmp_path / "cut" / "checkpoint.pt", weights_only=False)
    assert state["mid_epoch_step"] == 2 and state["epoch"] == 0
    resumed = run(tmp_path / "cut")
    for k in ref:
        torch.testing.assert_close(resumed[k], ref[k])
