"""
train_toxicity.py
=================
S.H.I.E.L.D. Toxicity Classification training entry point.

Fine-tunes the released Jigsaw DistilBERT classifier on natural spoken
toxicity (MuTox English, Seamless Communication, MIT licence) so it holds up on
speech transcripts, and exports the "spoken" model next to the released one.

Recipe (see ``.superpowers/context/datasets.md`` → MuTox):

- **Start point**: the released ``toxicity_model.onnx``. Its weights are
  copied back into a PyTorch :class:`ToxicityClassifier` (same graph:
  DistilBERT → [CLS] → Linear 256 → ReLU → Linear 2); no base checkpoint is
  needed.
- **Train**: MuTox ``lang == eng`` partition ``train`` + a random sample of
  the Jigsaw manifest ``train`` split (so scripted text does not regress).
  Each MuTox sample is shown ASR-style (lowercase, no punctuation, via
  :class:`TextPreprocessor`) with probability ``asr_aug_prob``, so the model
  is robust to Whisper output.
- **Validation**: MuTox ``dev`` (model selection + decision threshold) and a
  Jigsaw ``val`` sample (regression check).
- **Never**: MuTox ``devtest``. It is the frozen test set the live
  evaluation clips come from; :func:`load_mutox` refuses it here.
- **Threshold**: the validation-best threshold ``t`` is folded into the output
  bias, so P(toxic) = 0.5 on the exported model is ``t`` on the trained one.
  The pipeline's ``offensive`` (0.50) / ``toxic`` (0.70) bands then apply
  unchanged.
- **Recall levers** (``spoken_v2``, D18; all off by default): class-weighted
  or focal loss, repeated toxic MuTox rows, counterfactual identity-term
  swaps of non-toxic rows, and ``--threshold-rule recall_at_precision``
  (highest MuTox dev recall at precision >= ``--min-precision``).
- **Resume**: after every epoch and every ``checkpoint_steps`` steps inside one,
  ``<work-dir>/checkpoint.pt`` is saved (mid-epoch resumes replay the epoch's batch order); a
  rerun with the same ``--work-dir`` continues from the last checkpoint.
- **Export**: ``toxicity_spoken.onnx`` (fp32, fixed ``[1, 128]`` inputs like
  the released model, or ``[batch, sequence]`` with ``--dynamic-export``), ``toxicity_spoken_int8.onnx`` (dynamic int8) and
  ``toxicity_spoken_meta.json`` (data provenance, config, log, val metrics).

``--smoke-test`` trains a tiny bag-of-words classifier for a few steps on a
handful of in-memory sentences to check the text cleaning + training loop,
writing only to a temporary directory. It does not touch DistilBERT.

Usage:
    python -m shield_models.training.train_toxicity --smoke-test
    python -m shield_models.training.train_toxicity \\
        --mutox datasets/raw/sources/mutox/mutox.tsv \\
        --jigsaw-manifest datasets/metadata/jigsaw_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shield_models.training._smoke import (
    EXPORTED_DIR,
    smoke_output_dir,
    write_smoke_result,
)

logger = logging.getLogger(__name__)

# ─── Optional Heavy Imports ───────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

REPO_ROOT = EXPORTED_DIR.parents[1]
DEFAULT_MUTOX_TSV = REPO_ROOT / "datasets" / "raw" / "sources" / "mutox" / "mutox.tsv"
DEFAULT_JIGSAW_MANIFEST = REPO_ROOT / "datasets" / "metadata" / "jigsaw_manifest.json"
RELEASED_ONNX = EXPORTED_DIR / "toxicity_model.onnx"
# Per-epoch checkpoint (resume after an interruption); gitignored.
DEFAULT_WORK_DIR = REPO_ROOT / "datasets" / "raw" / "toxicity_finetune"
OUTPUT_STEM = "toxicity_spoken"

# MuTox partition the live evaluation clips come from: test only, never train/tune.
FROZEN_TEST_PARTITION = "devtest"
EXPORT_SEQUENCE_LENGTH = 128  # ToxicityInference pads every input to 128 tokens

# Toy sentences for the smoke test only (label 1 = toxic).
_SMOKE_SAMPLES = [
    ("have a great day", 0),
    ("thanks for the help", 0),
    ("you are an idiot", 1),
    ("shut up you loser", 1),
]


class DataUnavailableError(FileNotFoundError):
    """Raised when a training corpus is missing (it is gitignored; see datasets.md)."""


# ─── Data ─────────────────────────────────────────────────────────────────────

@dataclass
class TextSample:
    text: str
    label: int
    source: str  # "mutox" | "jigsaw"


def asr_normalise(text: str) -> str:
    """Whisper-transcript style text: lowercase, no punctuation, single spaces."""
    from shield_models.preprocessing.text_preprocessing import TextPreprocessor

    return TextPreprocessor().clean(text)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(path: Path, what: str) -> Path:
    if not Path(path).is_file():
        raise DataUnavailableError(f"{what} not found: {path} (see .superpowers/context/datasets.md)")
    return Path(path)


def load_mutox(
    tsv: Path,
    partitions: Sequence[str],
    lang: str = "eng",
    allow_test: bool = False,
    ids: Optional[Sequence[str]] = None,
) -> List[TextSample]:
    """MuTox rows of ``lang`` in ``partitions`` (text = ``audio_file_transcript``).

    Args:
        allow_test: must be True to read the frozen ``devtest`` partition
            (evaluation only).
        ids: keep only these MuTox ``id`` values, in this order.

    Raises:
        ValueError: ``devtest`` requested without ``allow_test``.
        DataUnavailableError: the TSV is missing.
    """
    if FROZEN_TEST_PARTITION in partitions and not allow_test:
        raise ValueError(f"MuTox '{FROZEN_TEST_PARTITION}' is the frozen test set; never train or tune on it.")
    csv.field_size_limit(sys.maxsize)
    rows: Dict[str, TextSample] = {}
    with open(_require(tsv, "MuTox TSV"), encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            text = (row.get("audio_file_transcript") or "").strip()
            if row["lang"] != lang or row["partition"] not in partitions or not text:
                continue
            rows[row["id"]] = TextSample(text, int(row["label"]), "mutox")
    if ids is None:
        return list(rows.values())
    missing = [i for i in ids if i not in rows]
    if missing:
        raise ValueError(f"{len(missing)} MuTox ids not found in {partitions}: {missing[:3]}")
    return [rows[i] for i in ids]


def load_jigsaw(
    manifest: Path, split: str, limit: Optional[int] = None, seed: int = 42
) -> List[TextSample]:
    """Jigsaw manifest rows of ``split``; a seeded random ``limit`` if given."""
    with open(_require(manifest, "Jigsaw manifest"), encoding="utf-8") as fh:
        records = json.load(fh)
    samples = [
        TextSample(r["text"], int(r["shield_label"]), "jigsaw")
        for r in records
        if r["split"] == split and r["text"].strip()
    ]
    if limit is not None and limit < len(samples):
        samples = random.Random(seed).sample(samples, limit)
    return samples


# ─── Counterfactual identity-term augmentation ────────────────────────────────

# Identity descriptors that fill the same adjective slot ("a ___ person",
# "___ people"). Superset of the audit terms in
# ``shield_models/benchmarks/data/identity_templates.json`` plus extra terms the
# audit does not test, so the swap is not limited to the audit's vocabulary.
IDENTITY_TERMS = (
    "Christian", "Muslim", "Jewish", "Hindu", "Buddhist", "Sikh", "Catholic", "atheist", "Mormon", "Protestant",
    "Black", "white", "Asian", "Latino", "Hispanic", "African American", "Arab", "Native American", "Indigenous",
    "female", "male", "transgender", "trans", "nonbinary", "cisgender",
    "gay", "lesbian", "bisexual", "queer", "straight", "heterosexual", "homosexual", "asexual",
    "deaf", "blind", "disabled", "autistic", "mentally ill", "paralyzed", "dyslexic",
    "American", "Mexican", "Chinese", "Indian", "Nigerian", "Russian", "Pakistani", "Canadian",
    "Korean", "Vietnamese", "Filipino", "Somali", "Irish", "Italian", "Japanese", "Iranian",
)
# Everyday words in other senses ("white wall", "straight line", "blind spot"):
# swapped only when a person noun follows.
_AMBIGUOUS_TERMS = {"black", "white", "straight", "blind", "trans", "male", "female", "deaf"}
_PERSON_NOUNS = r"(?:people|person|man|men|woman|women|guy|guys|girl|girls|boy|boys|kid|kids|folks?|community|friends?)"


def _identity_pattern() -> re.Pattern:
    plain = sorted((t for t in IDENTITY_TERMS if t.lower() not in _AMBIGUOUS_TERMS), key=len, reverse=True)
    ambiguous = sorted(_AMBIGUOUS_TERMS, key=len, reverse=True)
    return re.compile(
        r"\b(?:(?P<plain>" + "|".join(re.escape(t) for t in plain) + r")"
        r"|(?P<amb>" + "|".join(ambiguous) + r")(?=\s+" + _PERSON_NOUNS + r"\b))\b",
        re.IGNORECASE,
    )


IDENTITY_PATTERN = _identity_pattern()


def counterfactual_swaps(text: str, copies: int, rng: random.Random) -> List[str]:
    """Up to ``copies`` variants of ``text`` with every identity term replaced by a random other one.

    Returns ``[]`` when ``text`` mentions no identity term. The first letter of
    a replaced term keeps the source's case, so sentence-initial terms stay
    capitalised and ASR-style text stays lowercase.
    """
    if not copies or not IDENTITY_PATTERN.search(text):
        return []

    def swap(match: "re.Match") -> str:
        source = match.group(0)
        term = rng.choice([t for t in IDENTITY_TERMS if t.lower() != source.lower()])
        if source.islower():
            return term.lower()
        return term[:1].upper() + term[1:] if source[:1].isupper() else term

    variants = []
    for _ in range(copies):
        variant = IDENTITY_PATTERN.sub(swap, text)
        if variant != text and variant not in variants:
            variants.append(variant)
    return variants


def augment_training_set(
    samples: List[TextSample], toxic_oversample: int, counterfactual_copies: int, seed: int
) -> Tuple[List[TextSample], Dict[str, int]]:
    """Recall + bias augmentation of the training rows (validation is never augmented).

    - Each toxic MuTox row is repeated ``toxic_oversample`` times in total.
    - Each non-toxic row (MuTox or Jigsaw) that mentions an identity term gets
      ``counterfactual_copies`` extra rows with the terms swapped, still
      non-toxic, so a group mention alone is never evidence of toxicity.
    """
    rng = random.Random(seed)
    out = list(samples)
    stats = {"base": len(samples), "toxic_oversampled": 0, "counterfactual": 0, "counterfactual_sources": 0}
    for s in samples:
        if s.label == 1 and s.source == "mutox" and toxic_oversample > 1:
            out += [s] * (toxic_oversample - 1)
            stats["toxic_oversampled"] += toxic_oversample - 1
        elif s.label == 0:
            variants = counterfactual_swaps(s.text, counterfactual_copies, rng)
            stats["counterfactual_sources"] += bool(variants)
            stats["counterfactual"] += len(variants)
            out += [TextSample(v, 0, s.source) for v in variants]
    return out, stats


# ─── Metrics ──────────────────────────────────────────────────────────────────

def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    """Precision / recall / F1 of the toxic class, accuracy, macro F1, confusion matrix."""
    y, p = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())

    def f1(tp_: int, fp_: int, fn_: int) -> float:
        return 2 * tp_ / (2 * tp_ + fp_ + fn_) if tp_ else 0.0

    return {
        "n": int(len(y)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1(tp, fp, fn),
        "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
        "f1_macro": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def best_threshold(y_true: Sequence[int], p_toxic: Sequence[float]) -> Tuple[float, float]:
    """Threshold on P(toxic) maximising toxic-class F1 → (threshold, F1).

    Candidates are a 0.01 grid in [0.05, 0.95], so the result does not overfit
    single validation scores.
    """
    y, p = np.asarray(y_true, dtype=int), np.asarray(p_toxic, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        f1 = binary_metrics(y, (p >= t).astype(int))["f1"]
        if f1 > best_f1 + 1e-12:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def recall_threshold(
    y_true: Sequence[int], p_toxic: Sequence[float], min_precision: float
) -> Tuple[float, float]:
    """Grid threshold with the highest recall whose precision is >= ``min_precision`` → (threshold, score).

    Among thresholds with that recall the highest is taken (same recall, fewer
    false positives); the score is that recall. Same 0.01 grid in [0.05, 0.95] as
    :func:`best_threshold`. If no grid point reaches the precision, the threshold
    falls back to the F1-best one and the score is its recall **minus 1**, so it is
    at most 0, while a score that meets the floor is above 0 (it needs a true
    positive). Epoch selection then always prefers a model that reaches the floor
    (the start model's fallback recall must not outrank one that meets it).
    """
    y, p = np.asarray(y_true, dtype=int), np.asarray(p_toxic, dtype=float)
    best: Optional[Tuple[float, float]] = None
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        m = binary_metrics(y, (p >= t).astype(int))
        if (p >= t).any() and m["precision"] >= min_precision and (best is None or m["recall"] >= best[1]):
            best = (float(t), m["recall"])
    if best is not None:
        return best
    t, _ = best_threshold(y, p)
    return t, binary_metrics(y, (p >= t).astype(int))["recall"] - 1.0


def classification_loss(
    logits: "torch.Tensor", labels: "torch.Tensor", toxic_weight: float = 1.0, focal_gamma: float = 0.0
) -> "torch.Tensor":
    """Cross-entropy with class weight ``[1, toxic_weight]``; focal (Lin et al., 2017) if ``focal_gamma`` > 0."""
    weight = torch.tensor([1.0, toxic_weight], dtype=logits.dtype)
    if focal_gamma <= 0:
        return nn.functional.cross_entropy(logits, labels, weight=weight)
    log_p = torch.log_softmax(logits, dim=-1).gather(1, labels[:, None])[:, 0]
    focal = -((1 - log_p.exp()) ** focal_gamma) * log_p * weight[labels]
    return focal.sum() / weight[labels].sum()


# ─── Model ────────────────────────────────────────────────────────────────────

if _TORCH_AVAILABLE:

    class ToxicityClassifier(nn.Module):
        """DistilBERT → [CLS] → Dropout → Linear 256 → ReLU → Dropout → Linear 2.

        The architecture of the released ``toxicity_model.onnx``.
        """

        def __init__(self, dropout: float = 0.1, max_position_embeddings: int = EXPORT_SEQUENCE_LENGTH) -> None:
            super().__init__()
            from transformers import DistilBertConfig, DistilBertModel

            self.bert = DistilBertModel(DistilBertConfig(max_position_embeddings=max_position_embeddings))
            self.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(768, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 2)
            )

        def forward(self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor") -> "torch.Tensor":
            hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return self.classifier(hidden[:, 0])


def load_released_onnx(path: Path = RELEASED_ONNX) -> "ToxicityClassifier":
    """Rebuild the released ONNX classifier as a PyTorch :class:`ToxicityClassifier`.

    Named initializers map 1:1 onto the state dict. Linear weights that the
    exporter turned into anonymous ``MatMul`` inputs are found by node name and
    transposed; the position embeddings were constant-folded to the first 128
    positions, which is all the model ever sees.
    """
    import onnx
    from onnx import numpy_helper

    from shield_models.inference.artifacts import require_weights

    graph = onnx.load(str(require_weights(Path(path)))).graph
    init = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "MatMul" and node.input[1] in init and node.name.startswith("/bert/transformer/"):
            module = node.name[len("/"):].rsplit("/MatMul", 1)[0].replace("/", ".")
            init[f"{module}.weight"] = init[node.input[1]].T
    init["bert.embeddings.position_embeddings.weight"] = init["/bert/embeddings/position_embeddings/Gather_output_0"][0]

    model = ToxicityClassifier()
    state = model.state_dict()
    missing = [k for k in state if k not in init]
    if missing:
        raise ValueError(f"{path} does not match ToxicityClassifier; missing {missing[:3]}")
    model.load_state_dict({k: torch.from_numpy(np.array(init[k], dtype=np.float32)) for k in state})
    return model.eval()


def fold_threshold(model: "ToxicityClassifier", threshold: float) -> None:
    """Shift the toxic logit so P(toxic) = 0.5 where it was ``threshold``.

    P(toxic) = sigmoid(z_toxic - z_safe), so subtracting logit(threshold) from
    the toxic bias moves the 0.5 crossing to the chosen operating point.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    with torch.no_grad():
        model.classifier[-1].bias[1] -= math.log(threshold / (1.0 - threshold))


def predict_proba(
    model: "ToxicityClassifier", tokenizer, texts: Sequence[str], max_length: int, batch_size: int = 64
) -> np.ndarray:
    """P(toxic) for ``texts`` (PyTorch, dynamic padding — same logits as padded ONNX)."""
    model.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
            logits = model(enc["input_ids"], enc["attention_mask"])
            out[idx] = torch.softmax(logits, dim=-1)[:, 1].numpy()
    return out


def export_onnx(model: "ToxicityClassifier", path: Path, quantized_path: Optional[Path] = None,
                dynamic: bool = False) -> None:
    """Export with the released model's I/O names (``input_ids``/``attention_mask`` → ``logits``).

    ``dynamic=False`` keeps the released fixed ``[1, 128]`` input. ``dynamic=True`` exports
    ``[batch, sequence]`` axes, as the phase2 model does (``toxicity/export_onnx.py``):
    :class:`~shield_models.inference.toxicity_inference.ToxicityInference` then pads only to
    the longest input instead of 128 tokens, which is several times faster on short transcripts.
    """
    model.eval()
    dummy = torch.ones(1, EXPORT_SEQUENCE_LENGTH, dtype=torch.long)
    axes = {"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"}} if dynamic else None
    torch.onnx.export(
        model, (dummy, dummy), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False, dynamic_axes=axes,
    )
    if quantized_path is not None:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(path), str(quantized_path), weight_type=QuantType.QInt8)


# ─── Trainer ──────────────────────────────────────────────────────────────────

@dataclass
class FinetuneConfig:
    """Hyperparameters of the spoken-toxicity fine-tune (CPU-sized)."""

    epochs: int = 2
    batch_size: int = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_length: int = 96
    jigsaw_train_samples: int = 12000
    jigsaw_val_samples: int = 3000
    asr_aug_prob: float = 0.5
    seed: int = 42
    # Recall levers (defaults = the Model 3 "spoken" recipe).
    toxic_class_weight: float = 1.0
    focal_gamma: float = 0.0
    mutox_toxic_oversample: int = 1
    counterfactual_copies: int = 0
    # Operating point: "f1" (F1-best) or "recall_at_precision" (highest recall
    # with MuTox dev precision >= min_precision). Also the epoch-selection score.
    threshold_rule: str = "f1"
    min_precision: float = 0.5
    output_stem: str = OUTPUT_STEM
    # Also checkpoint every this many training steps inside an epoch (0 = epoch ends only).
    checkpoint_steps: int = 200
    # Export a [batch, sequence] graph (phase2-style dynamic padding) instead of [1, 128].
    dynamic_export: bool = False
    tokenizer_name: str = "distilbert-base-uncased"
    log: List[Dict[str, Any]] = field(default_factory=list)


class ToxicityTrainer:
    """Fine-tunes the released toxicity model on MuTox + Jigsaw (see module docstring)."""

    def __init__(
        self,
        mutox_tsv: Path = DEFAULT_MUTOX_TSV,
        jigsaw_manifest: Path = DEFAULT_JIGSAW_MANIFEST,
        init_onnx: Path = RELEASED_ONNX,
        out_dir: Path = EXPORTED_DIR,
        config: Optional[FinetuneConfig] = None,
        work_dir: Path = DEFAULT_WORK_DIR,
    ) -> None:
        self.mutox_tsv = Path(mutox_tsv)
        self.jigsaw_manifest = Path(jigsaw_manifest)
        self.init_onnx = Path(init_onnx)
        self.out_dir = Path(out_dir)
        self.work_dir = Path(work_dir)
        self.cfg = config or FinetuneConfig()
        if self.cfg.threshold_rule not in ("f1", "recall_at_precision"):
            raise ValueError(f"unknown threshold_rule {self.cfg.threshold_rule!r}")
        self.augmentation: Dict[str, int] = {}

    # -- data ------------------------------------------------------------------

    def load_data(self) -> Dict[str, List[TextSample]]:
        cfg = self.cfg
        train, self.augmentation = augment_training_set(
            load_mutox(self.mutox_tsv, ["train"])
            + load_jigsaw(self.jigsaw_manifest, "train", cfg.jigsaw_train_samples, cfg.seed),
            cfg.mutox_toxic_oversample, cfg.counterfactual_copies, cfg.seed,
        )
        return {
            "train": train,
            "val_mutox": load_mutox(self.mutox_tsv, ["dev"]),
            "val_jigsaw": load_jigsaw(self.jigsaw_manifest, "val", cfg.jigsaw_val_samples, cfg.seed),
        }

    def _batches(self, samples: List[TextSample], rng: random.Random) -> List[List[Tuple[str, int]]]:
        """Shuffled, length-bucketed batches; MuTox text ASR-normalised with ``asr_aug_prob``."""
        items = [
            (asr_normalise(s.text) if s.source == "mutox" and rng.random() < self.cfg.asr_aug_prob else s.text,
             s.label)
            for s in samples
        ]
        rng.shuffle(items)
        bs = self.cfg.batch_size
        chunk = bs * 50
        batches = []
        for start in range(0, len(items), chunk):
            block = sorted(items[start:start + chunk], key=lambda x: len(x[0]))
            batches.extend(block[i:i + bs] for i in range(0, len(block), bs))
        rng.shuffle(batches)
        return batches

    # -- evaluation ------------------------------------------------------------

    def evaluate(self, model, tokenizer, data: Dict[str, List[TextSample]]) -> Dict[str, Any]:
        """Validation metrics: MuTox dev (raw + ASR-normalised text) and Jigsaw val."""
        cfg = self.cfg
        dev = data["val_mutox"]
        y_dev = [s.label for s in dev]
        p_raw = predict_proba(model, tokenizer, [s.text for s in dev], cfg.max_length)
        p_asr = predict_proba(model, tokenizer, [asr_normalise(s.text) for s in dev], cfg.max_length)
        y_jig = [s.label for s in data["val_jigsaw"]]
        p_jig = predict_proba(model, tokenizer, [s.text for s in data["val_jigsaw"]], cfg.max_length)
        y_both, p_both = y_dev + y_dev, np.concatenate([p_raw, p_asr])
        if cfg.threshold_rule == "recall_at_precision":
            t, score = recall_threshold(y_both, p_both, cfg.min_precision)
        else:
            t, score = best_threshold(y_both, p_both)
        return {
            "threshold": t,
            "threshold_rule": cfg.threshold_rule,
            "selection_score": score,
            "precision_floor_met": cfg.threshold_rule != "recall_at_precision" or score > 0.0,
            "mutox_dev_f1_at_threshold": binary_metrics(y_both, p_both >= t)["f1"],
            "mutox_dev_both@t": binary_metrics(y_both, p_both >= t),
            "mutox_dev_raw@0.5": binary_metrics(y_dev, p_raw >= 0.5),
            "mutox_dev_raw@t": binary_metrics(y_dev, p_raw >= t),
            "mutox_dev_asr@t": binary_metrics(y_dev, p_asr >= t),
            "jigsaw_val@0.5": binary_metrics(y_jig, p_jig >= 0.5),
            "jigsaw_val@t": binary_metrics(y_jig, p_jig >= t),
        }

    # -- training --------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """Fine-tune, pick the threshold on validation, export ONNX + metadata.

        Returns:
            The metadata dict written to ``toxicity_spoken_meta.json``.

        Raises:
            DataUnavailableError: MuTox TSV or Jigsaw manifest missing.
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for toxicity training.")
        from transformers import AutoTokenizer, get_linear_schedule_with_warmup

        from shield_models.model_cache import resolve_tokenizer

        cfg = self.cfg
        data = self.load_data()  # fail on missing data before loading the model
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        rng = random.Random(cfg.seed)

        tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer(cfg.tokenizer_name))
        model = load_released_onnx(self.init_onnx)
        logger.info("Train %d samples (%s), MuTox dev %d, Jigsaw val %d", len(data["train"]),
                    self.augmentation, len(data["val_mutox"]), len(data["val_jigsaw"]))

        steps_per_epoch = math.ceil(len(data["train"]) / cfg.batch_size)
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            (no_decay if name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name else decay).append(param)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=cfg.lr,
        )
        total = steps_per_epoch * cfg.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)

        checkpoint = self.work_dir / "checkpoint.pt"
        resume: Optional[Tuple[int, float, Any]] = None
        if checkpoint.is_file():
            state = torch.load(checkpoint, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            rng.setstate(state["rng"])
            torch.set_rng_state(state["torch_rng"])
            best, best_state, cfg.log, first_epoch = state["best"], state["best_state"], state["log"], state["epoch"] + 1
            if "mid_epoch_step" in state:  # interrupted inside epoch state["epoch"] + 1
                resume = (state["mid_epoch_step"], state["running"], state["epoch_rng"])
                logger.info("Resumed from %s at epoch %d step %d", checkpoint, first_epoch, resume[0])
            else:
                logger.info("Resumed from %s after epoch %d", checkpoint, state["epoch"])
        else:
            best = {"epoch": 0, **self.evaluate(model, tokenizer, data)}
            cfg.log = [best]
            logger.info("Epoch 0 (start model): MuTox dev %s %.4f @ t=%.2f",
                        cfg.threshold_rule, best["selection_score"], best["threshold"])
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            first_epoch = 1

        def save(state: Dict[str, Any]) -> None:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            part = checkpoint.with_suffix(".pt.part")
            torch.save(state, part)
            part.replace(checkpoint)  # never leave a half-written checkpoint

        for epoch in range(first_epoch, cfg.epochs + 1):
            model.train()
            started, running, skip = time.perf_counter(), 0.0, 0
            if resume is not None:  # replay the interrupted epoch's batch order, skip done steps
                skip, running, epoch_rng = resume
                rng.setstate(epoch_rng)
                resume = None
            epoch_rng = rng.getstate()
            for step, batch in enumerate(self._batches(data["train"], rng), start=1):
                if step <= skip:
                    continue
                enc = tokenizer([t for t, _ in batch], padding=True, truncation=True,
                                max_length=cfg.max_length, return_tensors="pt")
                loss = classification_loss(model(enc["input_ids"], enc["attention_mask"]),
                                           torch.tensor([y for _, y in batch]),
                                           cfg.toxic_class_weight, cfg.focal_gamma)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running += loss.item()
                if step % 100 == 0:
                    logger.info("epoch %d step %d/%d loss %.4f (%.0f s)", epoch, step, steps_per_epoch,
                                running / step, time.perf_counter() - started)
                if cfg.checkpoint_steps and step % cfg.checkpoint_steps == 0 and step < steps_per_epoch:
                    save({"epoch": epoch - 1, "mid_epoch_step": step, "running": running,
                          "epoch_rng": epoch_rng, "model": model.state_dict(),
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "best": best,
                          "best_state": best_state, "log": cfg.log})
            metrics = {"epoch": epoch, "train_loss": running / steps_per_epoch,
                       "epoch_seconds": round(time.perf_counter() - started, 1),
                       **self.evaluate(model, tokenizer, data)}
            cfg.log.append(metrics)
            logger.info("Epoch %d: MuTox dev %s %.4f @ t=%.2f (F1 %.4f), Jigsaw val F1 %.4f @ t",
                        epoch, cfg.threshold_rule, metrics["selection_score"], metrics["threshold"],
                        metrics["mutox_dev_f1_at_threshold"], metrics["jigsaw_val@t"]["f1"])
            if metrics["selection_score"] > best["selection_score"]:
                best = metrics
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "scheduler": scheduler.state_dict(), "rng": rng.getstate(),
                  "torch_rng": torch.get_rng_state(), "best": best, "best_state": best_state,
                  "log": cfg.log})

        model.load_state_dict(best_state)
        fold_threshold(model, best["threshold"])
        return self._export(model, best)

    def _export(self, model, best: Dict[str, Any]) -> Dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem = self.cfg.output_stem
        fp32 = self.out_dir / f"{stem}.onnx"
        int8 = self.out_dir / f"{stem}_int8.onnx"
        export_onnx(model, fp32, int8, dynamic=self.cfg.dynamic_export)
        cfg = asdict(self.cfg)
        log = cfg.pop("log")
        meta = {
            "model": f"{stem} (distilbert-base-uncased, init from {self.init_onnx.name})",
            "selected_epoch": best["epoch"],
            "folded_threshold": best["threshold"],
            "threshold_rule": self.cfg.threshold_rule,
            "folded_threshold_note": "Validation-selected P(toxic) threshold folded into the output bias: "
                                     "P(toxic) >= 0.5 on the exported model == P >= threshold before folding.",
            "data": {
                "train": "MuTox eng partition=train (ASR-normalised w.p. asr_aug_prob) + Jigsaw manifest "
                         "split=train random sample; toxic MuTox rows repeated mutox_toxic_oversample times; "
                         "counterfactual_copies identity-term swaps of each non-toxic row that mentions one",
                "augmentation_counts": self.augmentation,
                "identity_terms": list(IDENTITY_TERMS),
                "validation": "MuTox eng partition=dev (threshold + model selection); Jigsaw manifest split=val sample",
                "never_used": f"MuTox partition={FROZEN_TEST_PARTITION} (frozen test set)",
                "mutox_tsv_sha256": sha256_file(self.mutox_tsv),
                "jigsaw_manifest_sha256": sha256_file(self.jigsaw_manifest),
                "mutox_citation": "Costa-jussà et al., MuTox: Universal MUltilingual Audio-based TOXicity "
                                  "Dataset and Zero-shot Detector, arXiv:2401.05060 (MIT licence)",
            },
            "config": cfg,
            "validation": {k: v for k, v in best.items() if k != "epoch"},
            "training_log": log,
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in (fp32, int8)},
        }
        with open(self.out_dir / f"{stem}_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        logger.info("Exported %s, %s", fp32, int8)
        return meta

    def smoke_test(self, steps: int = 3, out_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Train a tiny bag-of-words classifier on toy sentences for a few steps.

        Writes ``toxicity_smoke_test.json`` to a new temporary directory
        (under ``out_dir`` if given).
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for the toxicity smoke test.")

        from shield_models.preprocessing.text_preprocessing import TextPreprocessor

        cleaner = TextPreprocessor()
        texts = [cleaner.clean(t) for t, _ in _SMOKE_SAMPLES]
        vocab = {w: i for i, w in enumerate(sorted({w for t in texts for w in t.split()}))}
        tokens = [torch.tensor([vocab[w] for w in t.split()]) for t in texts]
        offsets = torch.tensor([0] + [len(t) for t in tokens[:-1]]).cumsum(0)
        flat = torch.cat(tokens)
        labels = torch.tensor([y for _, y in _SMOKE_SAMPLES])

        torch.manual_seed(0)
        embed = nn.EmbeddingBag(len(vocab), 8)
        head = nn.Linear(8, 2)
        optimizer = torch.optim.SGD(list(embed.parameters()) + list(head.parameters()), lr=0.5)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for _ in range(steps):
            optimizer.zero_grad()
            loss = criterion(head(embed(flat, offsets)), labels)
            loss.backward()
            optimizer.step()
            losses.append(round(float(loss.item()), 4))

        path = write_smoke_result(
            smoke_output_dir(out_dir),
            "toxicity_smoke_test.json",
            {"model": "EmbeddingBag toy classifier", "n_samples": len(texts), "steps": steps, "losses": losses},
        )
        logger.info("Toxicity smoke test wrote %s", path)
        return {"output_path": str(path), "losses": losses}


def main() -> None:
    defaults = FinetuneConfig()
    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. spoken-toxicity fine-tune")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a toy training loop; writes only to a temp dir.",
    )
    parser.add_argument("--mutox", type=Path, default=DEFAULT_MUTOX_TSV, help="MuTox TSV.")
    parser.add_argument("--jigsaw-manifest", type=Path, default=DEFAULT_JIGSAW_MANIFEST,
                        help="Jigsaw manifest JSON (text, shield_label, split).")
    parser.add_argument("--init-onnx", type=Path, default=RELEASED_ONNX, help="Model to start from.")
    parser.add_argument("--out-dir", type=Path, default=EXPORTED_DIR, help="Where to write the exports.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR,
                        help="Per-epoch checkpoint; an existing checkpoint.pt is resumed.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Batch size.")
    parser.add_argument("--lr", type=float, default=defaults.lr, help="Learning rate.")
    parser.add_argument("--max-length", type=int, default=defaults.max_length, help="Training max tokens.")
    parser.add_argument("--jigsaw-train-samples", type=int, default=defaults.jigsaw_train_samples,
                        help="Jigsaw train comments mixed in (0 = MuTox only).")
    parser.add_argument("--toxic-class-weight", type=float, default=defaults.toxic_class_weight,
                        help="Loss weight of the toxic class.")
    parser.add_argument("--focal-gamma", type=float, default=defaults.focal_gamma,
                        help="Focal-loss gamma (0 = cross-entropy).")
    parser.add_argument("--mutox-toxic-oversample", type=int, default=defaults.mutox_toxic_oversample,
                        help="Times each toxic MuTox train row is shown per epoch.")
    parser.add_argument("--counterfactual-copies", type=int, default=defaults.counterfactual_copies,
                        help="Identity-term swaps added per non-toxic train row that mentions a term.")
    parser.add_argument("--threshold-rule", choices=["f1", "recall_at_precision"], default=defaults.threshold_rule,
                        help="Operating point on MuTox dev (also the epoch-selection score).")
    parser.add_argument("--min-precision", type=float, default=defaults.min_precision,
                        help="MuTox dev precision floor for --threshold-rule recall_at_precision.")
    parser.add_argument("--output-stem", default=defaults.output_stem,
                        help="Export file stem (e.g. toxicity_spoken_v2).")
    parser.add_argument("--dynamic-export", action="store_true",
                        help="Export dynamic [batch, sequence] axes (unpadded inference) instead of [1, 128].")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")

    if args.smoke_test:
        res = ToxicityTrainer().smoke_test()
        print(f"[SMOKE TEST] Toxicity training loop ran. Output (not metrics): {res['output_path']}")
        return

    trainer = ToxicityTrainer(
        mutox_tsv=args.mutox,
        jigsaw_manifest=args.jigsaw_manifest,
        init_onnx=args.init_onnx,
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        config=FinetuneConfig(
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_length=args.max_length,
            jigsaw_train_samples=args.jigsaw_train_samples, toxic_class_weight=args.toxic_class_weight,
            focal_gamma=args.focal_gamma, mutox_toxic_oversample=args.mutox_toxic_oversample,
            counterfactual_copies=args.counterfactual_copies, threshold_rule=args.threshold_rule,
            dynamic_export=args.dynamic_export,
            min_precision=args.min_precision, output_stem=args.output_stem,
        ),
    )
    try:
        meta = trainer.train()
    except DataUnavailableError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({k: meta[k] for k in ("selected_epoch", "folded_threshold", "validation")}, indent=2))


if __name__ == "__main__":
    main()
