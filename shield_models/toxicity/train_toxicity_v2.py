"""
train_toxicity_v2.py
====================
Fine-tune a transformer toxicity classifier (binary toxic / non_toxic) for ASR transcripts.

What it does:
  - Loads the merged corpus from ``build_corpus.py`` (train / val / test CSVs).
  - Applies transcript-style noise (``augment_asr_noise``) to a share of training
    texts, re-sampled every epoch.
  - Trains with class-weighted CrossEntropy (``W_c = N / (C · N_c)``, as in Phase 1).
  - Selects the best epoch on validation macro F1, averaged over clean and ASR-noised val.
  - Saves the best checkpoint (Hugging Face format), validation/test logits and ``results.json``.

Supported base models (``--model``):
  distilbert → distilbert-base-uncased
  hatebert   → GroNLP/hateBERT
  roberta    → roberta-base
  or any Hugging Face id / local checkpoint directory.

Usage:
    python -m shield_models.toxicity.train_toxicity_v2 --model distilbert --epochs 3
    python -m shield_models.toxicity.train_toxicity_v2 --model roberta --train-limit 40000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from shield_models.preprocessing.text_preprocessing import TextPreprocessor
from shield_models.toxicity.augment_asr_noise import ASRNoiseAugmenter
from shield_models.toxicity.metrics import classification_report, toxic_probability

logger = logging.getLogger(__name__)

MODEL_ALIASES: Dict[str, str] = {
    "distilbert": "distilbert-base-uncased",
    "hatebert": "GroNLP/hateBERT",
    "roberta": "roberta-base",
}
DEFAULT_DATA_DIR = Path("datasets/processed/toxicity")
DEFAULT_RUNS_DIR = Path("shield_models/runs")
ID2LABEL = {0: "non_toxic", 1: "toxic"}


@dataclass
class TrainConfig:
    model: str = "distilbert"
    data_dir: str = str(DEFAULT_DATA_DIR)
    output_dir: Optional[str] = None
    epochs: int = 3
    batch_size: int = 32
    eval_batch_size: int = 128
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    dropout: float = 0.1
    max_length: int = 64
    asr_aug_prob: float = 0.5
    train_limit: Optional[int] = None
    val_limit: Optional[int] = None
    patience: int = 2
    seed: int = 13
    threads: Optional[int] = None
    save_checkpoint: bool = True

    @property
    def model_id(self) -> str:
        return MODEL_ALIASES.get(self.model, self.model)

    @property
    def run_dir(self) -> Path:
        name = Path(self.model).name if self.model not in MODEL_ALIASES else self.model
        return Path(self.output_dir) if self.output_dir else DEFAULT_RUNS_DIR / name


# ─── Data ─────────────────────────────────────────────────────────────────────


def stratified_sample(df: pd.DataFrame, limit: Optional[int], seed: int) -> pd.DataFrame:
    """Down-sample to ``limit`` rows keeping the label ratio."""
    if not limit or len(df) <= limit:
        return df.reset_index(drop=True)
    frac = limit / len(df)
    parts = [group.sample(frac=frac, random_state=seed) for _, group in df.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_split(data_dir: Path, split: str, limit: Optional[int], seed: int) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{split}.csv", keep_default_na=False)
    return stratified_sample(df, limit, seed)


_PREPROCESSOR = TextPreprocessor()


def noisy_copy(texts: List[str], seed: int) -> List[str]:
    """Deterministic ASR-noised copy of an evaluation split, normalized like inference input."""
    return _PREPROCESSOR.clean_batch(ASRNoiseAugmenter(seed=seed).augment_batch(texts))


class Collator:
    """Tokenizes a batch, applying ASR noise to a random share of training texts.

    Every text is re-normalized with the Issue #1 ``TextPreprocessor`` after noise, so
    training input matches what ``ToxicityInference`` feeds the model at runtime.
    """

    def __init__(self, tokenizer, max_length: int, augmenter: Optional[ASRNoiseAugmenter] = None,
                 aug_prob: float = 0.0, seed: int = 13) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augmenter = augmenter
        self.aug_prob = aug_prob
        self._rng = random.Random(seed)

    def __call__(self, batch: List[Tuple[str, int]]):
        texts = [text for text, _ in batch]
        if self.augmenter is not None:
            texts = [self.augmenter.augment(t) if self._rng.random() < self.aug_prob else t for t in texts]
        texts = _PREPROCESSOR.clean_batch(texts)
        encoded = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
        # Only the two inputs the ONNX export takes; BERT's token_type_ids default to zeros.
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
                "labels": torch.tensor([label for _, label in batch], dtype=torch.long)}


def make_loader(texts: List[str], labels: List[int], collator: Collator, batch_size: int,
                shuffle: bool) -> DataLoader:
    pairs = list(zip(texts, [int(label) for label in labels]))
    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


# ─── Model ────────────────────────────────────────────────────────────────────


def dropout_overrides(model_id: str, dropout: float) -> Dict[str, float]:
    """Config keys controlling dropout differ between DistilBERT and BERT/RoBERTa."""
    if "distilbert" in model_id.lower():
        return {"dropout": dropout, "seq_classif_dropout": dropout}
    return {"hidden_dropout_prob": dropout, "classifier_dropout": dropout}


def load_model_and_tokenizer(model_id: str, dropout: float):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2, id2label=ID2LABEL, label2id={v: k for k, v in ID2LABEL.items()},
        **dropout_overrides(model_id, dropout),
    )
    return model, tokenizer


@torch.no_grad()
def predict_logits(model, loader: DataLoader) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        batch.pop("labels")
        chunks.append(model(**batch).logits.float().numpy())
    return np.concatenate(chunks) if chunks else np.zeros((0, 2), dtype=np.float32)


# ─── Training ─────────────────────────────────────────────────────────────────


def train(config: TrainConfig) -> Dict:
    """Fine-tune, select the best epoch, evaluate on test and save artifacts."""
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    np.random.seed(config.seed)
    if config.threads:
        torch.set_num_threads(config.threads)
    data_dir = Path(config.data_dir)
    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_split(data_dir, "train", config.train_limit, config.seed)
    val_df = load_split(data_dir, "val", config.val_limit, config.seed)
    test_df = load_split(data_dir, "test", None, config.seed)
    model, tokenizer = load_model_and_tokenizer(config.model_id, config.dropout)

    class_weights = TextPreprocessor.compute_class_weights(train_df["label"].tolist())
    weight_tensor = torch.tensor([class_weights.get(0, 1.0), class_weights.get(1, 1.0)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    train_collator = Collator(tokenizer, config.max_length, ASRNoiseAugmenter(seed=config.seed),
                              config.asr_aug_prob, config.seed)
    eval_collator = Collator(tokenizer, config.max_length)
    train_loader = make_loader(train_df["text"].tolist(), train_df["label"].tolist(), train_collator,
                               config.batch_size, shuffle=True)
    val_sets = {
        "clean": val_df["text"].tolist(),
        "asr_noisy": noisy_copy(val_df["text"].tolist(), config.seed + 1),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = max(1, len(train_loader) * config.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(config.warmup_ratio * total_steps), total_steps)

    history: List[Dict] = []
    best_score, best_epoch, epochs_without_gain = -1.0, 0, 0
    best_dir = run_dir / "best"
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start, running_loss = time.perf_counter(), 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()
            if step % 50 == 0:
                rate = step / (time.perf_counter() - epoch_start)
                logger.info("epoch %d step %d/%d loss %.4f (%.2f steps/s)",
                            epoch, step, len(train_loader), running_loss / step, rate)

        val_metrics = {}
        for name, texts in val_sets.items():
            logits = predict_logits(model, make_loader(texts, val_df["label"].tolist(), eval_collator,
                                                       config.eval_batch_size, shuffle=False))
            val_metrics[name] = classification_report(val_df["label"], toxic_probability(logits))
        score = float(np.mean([m["f1_macro"] for m in val_metrics.values()]))
        entry = {"epoch": epoch, "train_loss": running_loss / max(len(train_loader), 1),
                 "val_f1_macro_clean": val_metrics["clean"]["f1_macro"],
                 "val_f1_macro_asr_noisy": val_metrics["asr_noisy"]["f1_macro"],
                 "selection_score": score, "epoch_seconds": time.perf_counter() - epoch_start}
        history.append(entry)
        logger.info("epoch %d: %s", epoch, json.dumps(entry))

        if score > best_score:
            best_score, best_epoch, epochs_without_gain = score, epoch, 0
            if config.save_checkpoint:
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= config.patience:
                logger.info("Early stopping after epoch %d", epoch)
                break

    if config.save_checkpoint:
        model = AutoModelForSequenceClassification.from_pretrained(best_dir)
    results = {
        "model": config.model_id,
        "config": asdict(config),
        "class_weights": class_weights,
        "n_train": int(len(train_df)), "n_val": int(len(val_df)), "n_test": int(len(test_df)),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "train_seconds": time.perf_counter() - started,
        "history": history,
        **evaluate_and_dump_logits(model, eval_collator, config, val_df, test_df, run_dir),
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    logger.info("Saved %s", run_dir / "results.json")
    return results


def evaluate_and_dump_logits(model, collator: Collator, config: TrainConfig, val_df: pd.DataFrame,
                             test_df: pd.DataFrame, run_dir: Path) -> Dict:
    """Save val/test logits (clean and ASR-noised) for calibration, and report test metrics."""
    out: Dict[str, Dict] = {"val_metrics": {}, "test_metrics": {}}
    for split, df in (("val", val_df), ("test", test_df)):
        variants = {"clean": df["text"].tolist(), "asr_noisy": noisy_copy(df["text"].tolist(), config.seed + 1)}
        for variant, texts in variants.items():
            logits = predict_logits(model, make_loader(texts, df["label"].tolist(), collator,
                                                       config.eval_batch_size, shuffle=False))
            np.save(run_dir / f"{split}_{variant}_logits.npy", logits)
            out[f"{split}_metrics"][variant] = classification_report(df["label"], toxic_probability(logits))
        np.save(run_dir / f"{split}_labels.npy", df["label"].to_numpy())
    return out


def parse_args(argv: Optional[List[str]] = None) -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Fine-tune a toxicity transformer.")
    for field_name, value in asdict(defaults).items():
        flag = "--" + field_name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        else:
            kind = type(value) if value is not None else (str if field_name in ("output_dir",) else int)
            parser.add_argument(flag, type=kind, default=value)
    return TrainConfig(**vars(parser.parse_args(argv)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    results = train(parse_args())
    test = results["test_metrics"]
    print(f"\n[OK] {results['model']} — best epoch {results['best_epoch']}")
    for variant, metrics in test.items():
        print(f"  test/{variant}: accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
