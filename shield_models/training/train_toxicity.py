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
- **Resume**: after every epoch ``<work-dir>/checkpoint.pt`` is saved; a
  rerun with the same ``--work-dir`` continues after the last finished epoch.
- **Export**: ``toxicity_spoken.onnx`` (fp32, fixed ``[1, 128]`` inputs like
  the released model), ``toxicity_spoken_int8.onnx`` (dynamic int8) and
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


def export_onnx(model: "ToxicityClassifier", path: Path, quantized_path: Optional[Path] = None) -> None:
    """Export with the released model's I/O contract (``input_ids``/``attention_mask`` [1, 128] → ``logits``)."""
    model.eval()
    dummy = torch.ones(1, EXPORT_SEQUENCE_LENGTH, dtype=torch.long)
    torch.onnx.export(
        model, (dummy, dummy), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False,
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

    # -- data ------------------------------------------------------------------

    def load_data(self) -> Dict[str, List[TextSample]]:
        cfg = self.cfg
        return {
            "train": load_mutox(self.mutox_tsv, ["train"])
            + load_jigsaw(self.jigsaw_manifest, "train", cfg.jigsaw_train_samples, cfg.seed),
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
        t, f1 = best_threshold(y_dev + y_dev, np.concatenate([p_raw, p_asr]))
        return {
            "threshold": t,
            "mutox_dev_f1_at_threshold": f1,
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
        logger.info("Train %d samples, MuTox dev %d, Jigsaw val %d",
                    len(data["train"]), len(data["val_mutox"]), len(data["val_jigsaw"]))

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
        criterion = nn.CrossEntropyLoss()

        checkpoint = self.work_dir / "checkpoint.pt"
        if checkpoint.is_file():
            state = torch.load(checkpoint, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            rng.setstate(state["rng"])
            torch.set_rng_state(state["torch_rng"])
            best, best_state, cfg.log, first_epoch = state["best"], state["best_state"], state["log"], state["epoch"] + 1
            logger.info("Resumed from %s after epoch %d", checkpoint, state["epoch"])
        else:
            best = {"epoch": 0, **self.evaluate(model, tokenizer, data)}
            cfg.log = [best]
            logger.info("Epoch 0 (released model): MuTox dev F1 %.4f @ t=%.2f",
                        best["mutox_dev_f1_at_threshold"], best["threshold"])
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            first_epoch = 1

        for epoch in range(first_epoch, cfg.epochs + 1):
            model.train()
            started, running = time.perf_counter(), 0.0
            for step, batch in enumerate(self._batches(data["train"], rng), start=1):
                enc = tokenizer([t for t, _ in batch], padding=True, truncation=True,
                                max_length=cfg.max_length, return_tensors="pt")
                loss = criterion(model(enc["input_ids"], enc["attention_mask"]),
                                 torch.tensor([y for _, y in batch]))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running += loss.item()
                if step % 100 == 0:
                    logger.info("epoch %d step %d/%d loss %.4f (%.0f s)", epoch, step, steps_per_epoch,
                                running / step, time.perf_counter() - started)
            metrics = {"epoch": epoch, "train_loss": running / steps_per_epoch,
                       "epoch_seconds": round(time.perf_counter() - started, 1),
                       **self.evaluate(model, tokenizer, data)}
            cfg.log.append(metrics)
            logger.info("Epoch %d: MuTox dev F1 %.4f @ t=%.2f, Jigsaw val F1 %.4f @ t",
                        epoch, metrics["mutox_dev_f1_at_threshold"], metrics["threshold"],
                        metrics["jigsaw_val@t"]["f1"])
            if metrics["mutox_dev_f1_at_threshold"] > best["mutox_dev_f1_at_threshold"]:
                best = metrics
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            self.work_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state(), "best": best, "best_state": best_state,
                        "log": cfg.log}, checkpoint)

        model.load_state_dict(best_state)
        fold_threshold(model, best["threshold"])
        return self._export(model, best)

    def _export(self, model, best: Dict[str, Any]) -> Dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        fp32 = self.out_dir / f"{OUTPUT_STEM}.onnx"
        int8 = self.out_dir / f"{OUTPUT_STEM}_int8.onnx"
        export_onnx(model, fp32, int8)
        cfg = asdict(self.cfg)
        log = cfg.pop("log")
        meta = {
            "model": f"{OUTPUT_STEM} (distilbert-base-uncased, init from {self.init_onnx.name})",
            "selected_epoch": best["epoch"],
            "folded_threshold": best["threshold"],
            "folded_threshold_note": "Validation-best P(toxic) threshold folded into the output bias: "
                                     "P(toxic) >= 0.5 on the exported model == P >= threshold before folding.",
            "data": {
                "train": "MuTox eng partition=train (ASR-normalised w.p. asr_aug_prob) + Jigsaw manifest "
                         "split=train random sample",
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
        with open(self.out_dir / f"{OUTPUT_STEM}_meta.json", "w", encoding="utf-8") as fh:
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
            jigsaw_train_samples=args.jigsaw_train_samples,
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
