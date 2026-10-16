"""
train_ser.py
============
Reproducible training of SER v2: frozen ``facebook/wav2vec2-base`` layer 3,
mean+std pooling (1536-d), MLP head, trained on RAVDESS + TESS.

Architecture, preprocessing and labels are rebuilt from the shipped
``ser_w2v_full.onnx`` (see ``shield_models/ser/model.py``); loading the public
wav2vec2-base checkpoint with the shipped head reproduces the shipped logits
to ~1e-5, i.e. the backbone was never fine-tuned and only the head, ``mu`` and
``sd`` are learned. The original head hyperparameters were not recorded;
the defaults below are this recipe's, not a copy of the original run.

Pipeline (``SERTrainer.train``)::

    manifest (shield_models/preprocessing/ser_datasets.py)
      ─► pooled layer-3 features, cached per split/condition   (backbone frozen)
           train: clean + ``aug_copies`` random degradations (noise 5/10/20 dB, mic, mic+noise)
           val:   clean, both            test: clean, noise10, mic, both
           crop:  ``crop_copies`` random 0.5–1 s crops per clip that pass the live
                  energy VAD, half of them degraded (short-window augmentation)
           val:   + every live 0.5 s / 1 s analysis window when crops are on
      ─► head variants "clean" (clean train features), "aug" (clean + degraded)
           and "crop" (clean + degraded + crops, only with ``crop_copies`` > 0)
           AdamW, cross-entropy, early stopping on the mean validation accuracy
           over the conditions (val_clean, val_both[, val_win0.5, val_win1])
      ─► final = variant with the higher validation score
      ─► export ser_w2v_full.onnx + ser_w2v_full_int8.onnx + ser_w2v_meta.json
      ─► calibrate_thresholds on the validation split (exported int8 model)
      ─► test-split report, once, written to ser_w2v_evaluation.json

Outputs go to ``--out-dir`` (default ``runs/ser/<timestamp>``), never straight
into ``shield_models/exported``; copy the files there after review.

Usage::

    python -m shield_models.training.train_ser --manifest datasets/metadata/ser_manifest.csv \\
        --data-root datasets/raw --out-dir runs/ser/v2
    python -m shield_models.training.train_ser --smoke-test
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shield_models.training._smoke import smoke_output_dir, write_smoke_result

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

VAL_CONDITIONS = ("clean", "both")
# Live analysis windows (seconds) scored on validation when crop augmentation is on.
VAL_WINDOWS = (0.5, 1.0)
TEST_CONDITIONS = ("clean", "noise10", "mic", "both")


@dataclass
class SERTrainConfig:
    """Recipe hyperparameters (all recorded in the run's ``train_config.json``)."""

    manifest: Optional[str] = None
    data_root: str = "datasets/raw"
    out_dir: Optional[str] = None
    backbone: str = "facebook/wav2vec2-base"
    backbone_revision: Optional[str] = None
    layer: int = 3
    aug_copies: int = 2
    epochs: int = 100
    patience: int = 15
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    seed: int = 42
    threads: int = 2
    crop_copies: int = 0
    crop_seconds: Tuple[float, float] = (0.5, 1.0)
    features_dir: Optional[str] = None
    variants: Tuple[str, ...] = field(default_factory=lambda: ("clean", "aug"))


# ─── Short-window inputs ──────────────────────────────────────────────────────

def random_crops(audio: np.ndarray, copies: int, seconds: Tuple[float, float],
                 rng: np.random.Generator, sample_rate: int = 16_000) -> List[np.ndarray]:
    """``copies`` random crops of ``seconds[0]``–``seconds[1]`` the live VAD calls speech.

    The live VAD checks the last 0.5 s chunk of a window, so a crop is only
    kept if that chunk passes the energy gate at the clip's speech level
    (:func:`~shield_models.ser.live_trigger.level_gain`) (up to 20 tries per crop; a clip
    without speech yields fewer crops). Every other crop is degraded with
    :func:`augment_random`, as the "aug" variant degrades whole clips.
    """
    from shield_models.preprocessing.ser_augment import augment_random
    from shield_models.ser.live_trigger import CHUNK_SECONDS, is_speech, level_gain

    audio = np.asarray(audio, dtype=np.float32)
    chunk = int(CHUNK_SECONDS * sample_rate)
    gain = level_gain(audio, sample_rate)
    crops: List[np.ndarray] = []
    for i in range(copies):
        size = min(len(audio), int(rng.uniform(*seconds) * sample_rate))
        for _ in range(20):
            start = int(rng.integers(0, len(audio) - size + 1))
            crop = audio[start:start + size]
            if is_speech(crop[-chunk:], gain):
                crops.append(augment_random(crop, rng) if i % 2 else crop)
                break
    return crops


def live_windows(audio: np.ndarray, seconds: float) -> List[np.ndarray]:
    """Every analysis window of ``seconds`` the live path scores (speech chunks, levelled VAD).

    A clip shorter than one live chunk is returned whole.
    """
    from shield_models.ser.live_trigger import (
        CHUNK_SECONDS,
        analysis_window,
        chunk_ends,
        is_speech,
        level_gain,
    )

    size = int(CHUNK_SECONDS * 16_000)
    if len(audio) < size:
        return [np.asarray(audio, dtype=np.float32)]
    gain = level_gain(audio)
    return [analysis_window(audio, e, seconds) for e in chunk_ends(len(audio))
            if is_speech(audio[e - size:e], gain)]


# ─── Head training on cached features ─────────────────────────────────────────

def standardise_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-dimension mean / std of the training features (baked into the ONNX as mu / sd)."""
    return x.mean(0).astype(np.float32), np.maximum(x.std(0), 1e-6).astype(np.float32)


def train_head(x_train: np.ndarray, y_train: np.ndarray, val: Dict[str, Tuple[np.ndarray, np.ndarray]],
               cfg: SERTrainConfig, mu: np.ndarray, sd: np.ndarray) -> Dict[str, Any]:
    """Fit an :class:`SERHead` with early stopping on mean validation accuracy.

    Args:
        x_train, y_train: raw pooled features (N, 1536) and label indices.
        val: ``{condition: (features, labels)}``; the score is the mean accuracy over them.
        mu, sd: training feature statistics used to standardise every input.
    """
    from shield_models.ser.model import SERHead

    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    xt = torch.from_numpy(((x_train - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.int64))
    vt = {c: (torch.from_numpy(((x - mu) / sd).astype(np.float32)), y) for c, (x, y) in val.items()}

    head = SERHead(in_dim=xt.shape[1], dropout=cfg.dropout)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    best: Dict[str, Any] = {"score": -1.0}
    history: List[Dict[str, float]] = []
    stale = 0
    for epoch in range(cfg.epochs):
        head.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(xt), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2:  # BatchNorm needs > 1 sample
                continue
            opt.zero_grad()
            loss = loss_fn(head(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            accs = {c: float((head(x).argmax(1).numpy() == y).mean()) for c, (x, y) in vt.items()}
        score = float(np.mean(list(accs.values())))
        history.append({"epoch": epoch, "train_loss": total / len(xt), **{f"val_{c}": a for c, a in accs.items()}})
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "val": accs, "state": copy.deepcopy(head.state_dict())}
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    head.load_state_dict(best["state"])
    head.eval()
    return {"head": head, "best_epoch": best["epoch"], "val": best["val"],
            "score": best["score"], "history": history}


# ─── Trainer ──────────────────────────────────────────────────────────────────

class SERTrainer:
    """End-to-end SER v2 training entry point."""

    def __init__(self, config: Optional[SERTrainConfig] = None, **overrides: Any) -> None:
        cfg = config or SERTrainConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        self.cfg = cfg

    # -- features --------------------------------------------------------------
    def _features(self, backbone: Any, clips: Sequence[Any], condition: str, copies: int,
                  cache: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Pooled features for ``clips`` (cached as ``.npz``).

        ``condition="augment"`` produces ``copies`` random degradations per clip,
        ``"crop"`` ``copies`` random short crops (:func:`random_crops`) and
        ``"win<seconds>"`` every live analysis window of that length
        (:func:`live_windows`).
        """
        from shield_models.preprocessing.ser_augment import apply_condition, augment_random
        from shield_models.preprocessing.ser_datasets import LABELS, load_audio
        from shield_models.ser.model import pooled_features

        key = hashlib.sha256("|".join(c.path for c in clips).encode()).hexdigest()[:12]
        path = cache / f"{condition}_x{copies}_{key}.npz"
        if condition == "crop":
            path = path.with_name(f"crop_x{copies}_{self.cfg.crop_seconds[0]:g}-{self.cfg.crop_seconds[1]:g}"
                                  f"_{key}.npz")
        if path.exists():
            data = np.load(path)
            return data["x"], data["y"]
        rng = np.random.default_rng([self.cfg.seed, len(clips), copies])
        xs, ys = [], []
        for n, clip in enumerate(clips):
            audio = load_audio(Path(self.cfg.data_root) / clip.path)
            if condition == "crop":
                inputs = random_crops(audio, copies, self.cfg.crop_seconds, rng)
            elif condition.startswith("win"):
                inputs = live_windows(audio, float(condition[3:]))
            elif condition == "augment":
                inputs = [augment_random(audio, rng) for _ in range(copies)]
            else:
                inputs = [apply_condition(audio, condition, rng) for _ in range(copies)]
            for a in inputs:
                xs.append(pooled_features(backbone, torch.from_numpy(a)).numpy())
                ys.append(LABELS.index(clip.label))
            if n % 200 == 0:
                logger.info("features %s: %d/%d clips", condition, n, len(clips))
        x, y = np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(path, x=x, y=y)
        return x, y

    # -- main ------------------------------------------------------------------
    def train(self, backbone: Any = None) -> Dict[str, Any]:
        """Run the full recipe. ``backbone`` may be injected (tests use a tiny random one)."""
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for SER training.")
        from shield_models.preprocessing.ser_datasets import read_manifest
        from shield_models.ser import calibrate_thresholds
        from shield_models.ser.export import (
            build_meta,
            check_export,
            export_onnx,
            quantize_int8,
            write_json,
        )
        from shield_models.ser.model import SERFullModel, load_backbone

        cfg = self.cfg
        if not cfg.manifest:
            raise ValueError("SERTrainConfig.manifest is required (see ser_datasets.py manifest).")
        torch.set_num_threads(cfg.threads)
        out = Path(cfg.out_dir or f"runs/ser/{time.strftime('%Y%m%d-%H%M%S')}")
        out.mkdir(parents=True, exist_ok=True)
        write_json({k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
                   out / "train_config.json")

        clips = {s: read_manifest(Path(cfg.manifest), split=s) for s in ("train", "val", "test")}
        if not clips["train"] or not clips["val"]:
            raise ValueError("The manifest needs non-empty train and val splits.")
        backbone = backbone if backbone is not None else load_backbone(cfg.backbone, cfg.layer, cfg.backbone_revision)
        cache = Path(cfg.features_dir) if cfg.features_dir else out / "features"

        x_clean, y_clean = self._features(backbone, clips["train"], "clean", 1, cache)
        x_aug, y_aug = self._features(backbone, clips["train"], "augment", cfg.aug_copies, cache)
        val_conditions = list(VAL_CONDITIONS)
        variants = list(cfg.variants)
        if cfg.crop_copies > 0:
            x_crop, y_crop = self._features(backbone, clips["train"], "crop", cfg.crop_copies, cache)
            val_conditions += [f"win{w:g}" for w in VAL_WINDOWS]
            variants += [] if "crop" in variants else ["crop"]
        elif "crop" in variants:
            raise ValueError("The 'crop' variant needs crop_copies > 0.")
        val = {c: self._features(backbone, clips["val"], c, 1, cache) for c in val_conditions}

        runs = {}
        for variant in variants:
            if variant == "clean":
                x, y = x_clean, y_clean
            elif variant == "aug":
                x, y = np.concatenate([x_clean, x_aug]), np.concatenate([y_clean, y_aug])
            else:
                x, y = np.concatenate([x_clean, x_aug, x_crop]), np.concatenate([y_clean, y_aug, y_crop])
            mu, sd = standardise_stats(x)
            res = train_head(x, y, val, cfg, mu, sd)
            runs[variant] = {**res, "mu": mu, "sd": sd}
            logger.info("variant %s: best epoch %d, val %s", variant, res["best_epoch"], res["val"])
        final = max(runs, key=lambda v: runs[v]["score"])
        best = runs[final]

        torch.save({"head": best["head"].state_dict(), "mu": best["mu"], "sd": best["sd"],
                    "config": asdict(cfg), "variant": final}, out / "ser_head.pt")
        model = SERFullModel(backbone, best["head"], torch.from_numpy(best["mu"]),
                             torch.from_numpy(best["sd"])).eval()
        fp32 = export_onnx(model, out / "ser_w2v_full.onnx")
        probe = np.random.default_rng(0).standard_normal(16_000).astype(np.float32) * 0.1
        export_diff = check_export(model, fp32, probe)
        int8 = quantize_int8(fp32, out / "ser_w2v_full_int8.onnx")

        # Calibrate on validation with the int8 file the backend runs.
        meta_path = write_json(build_meta({"clean": 1.0, "degraded": 1.0}, 0.5, final_model=final),
                               out / "ser_w2v_meta.json")
        calib = calibrate_thresholds.run(Path(cfg.manifest), Path(cfg.data_root), int8,
                                         out / "thresholds.json", meta=meta_path, seed=cfg.seed)

        report = {
            "final_model": final,
            "comparison_table": {v: {"val_" + c: a for c, a in r["val"].items()} for v, r in runs.items()},
            "best_epoch": {v: r["best_epoch"] for v, r in runs.items()},
            "export_max_abs_logit_diff": export_diff,
            "calibration": {k: calib[k] for k in ("temperature", "temperature_fitted", "anger_threshold", "metrics")},
            "test": self._test_report(int8, clips["test"]) if clips["test"] else None,
            "n_clips": {s: len(c) for s, c in clips.items()},
        }
        write_json(report, out / "ser_w2v_evaluation.json")
        write_json({v: r["history"] for v, r in runs.items()}, out / "training_history.json")
        logger.info("SER v2 run written to %s (final=%s)", out, final)
        return {"out_dir": str(out), **report}

    def _test_report(self, model_path: Path, clips: Sequence[Any]) -> Dict[str, Any]:
        """Held-out test accuracy per condition (computed once, never used for selection)."""
        from shield_models.ser.calibrate_thresholds import score_clips
        from shield_models.ser.evaluation import OnnxSER, label_indices, macro_f1

        runner = OnnxSER(model_path)
        labels = label_indices(clips)
        corpus = np.array([c.corpus for c in clips])
        report = {}
        for cond in TEST_CONDITIONS:
            # Top-1 is temperature-invariant, so raw logits suffice.
            pred = score_clips(runner, clips, Path(self.cfg.data_root), cond, self.cfg.seed).argmax(1)
            entry = {"acc": float(np.mean(pred == labels)), "macro_f1": macro_f1(pred, labels)}
            for name in ("ravdess", "tess"):
                m = corpus == name
                if m.any():
                    entry[f"acc_{name}"] = float(np.mean(pred[m] == labels[m]))
            report[cond] = entry
        return report

    # -- smoke -----------------------------------------------------------------
    def smoke_test(self, steps: int = 2, out_dir: Optional[Path] = None) -> Dict[str, Any]:
        """A few head-training epochs on random features (no backbone, no data).

        Writes ``ser_smoke_test.json`` to a new temporary directory (under
        ``out_dir`` if given). Its values are not metrics.
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for the SER smoke test.")
        rng = np.random.default_rng(0)
        x = rng.standard_normal((32, 1536)).astype(np.float32)
        y = rng.integers(0, 7, 32)
        cfg = copy.deepcopy(self.cfg)
        cfg.epochs, cfg.patience, cfg.batch_size = steps, steps, 16
        mu, sd = standardise_stats(x)
        res = train_head(x, y, {"clean": (x[:8], y[:8])}, cfg, mu, sd)
        losses = [round(h["train_loss"], 4) for h in res["history"]]
        path = write_smoke_result(smoke_output_dir(out_dir), "ser_smoke_test.json",
                                  {"model": "SERHead (random features)", "steps": steps, "losses": losses})
        logger.info("SER smoke test wrote %s", path)
        return {"output_path": str(path), "losses": losses}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. SER v2 training (wav2vec2 layer 3 + MLP)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Train the head on random features for a few epochs; writes only to a temp dir.")
    parser.add_argument("--manifest", type=str, help="ser_manifest.csv from ser_datasets.py.")
    parser.add_argument("--data-root", type=str, default=SERTrainConfig.data_root)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=SERTrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=SERTrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=SERTrainConfig.lr)
    parser.add_argument("--aug-copies", type=int, default=SERTrainConfig.aug_copies)
    parser.add_argument("--seed", type=int, default=SERTrainConfig.seed)
    parser.add_argument("--threads", type=int, default=SERTrainConfig.threads)
    parser.add_argument("--crop-copies", type=int, default=SERTrainConfig.crop_copies,
                        help="Random 0.5-1 s training crops per clip; adds the 'crop' head variant.")
    parser.add_argument("--variants", nargs="+", default=list(SERTrainConfig().variants),
                        choices=("clean", "aug", "crop"), help="Head variants to train.")
    parser.add_argument("--features-dir", type=str, default=None,
                        help="Feature cache shared between runs (default <out-dir>/features).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s — %(message)s")
    if args.smoke_test:
        res = SERTrainer().smoke_test()
        print(f"[SMOKE TEST] SER head training loop ran. Output (not metrics): {res['output_path']}")
        return
    if not args.manifest:
        parser.error("--manifest is required (python -m shield_models.preprocessing.ser_datasets manifest)")

    cfg = SERTrainConfig(manifest=args.manifest, data_root=args.data_root, out_dir=args.out_dir,
                         epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                         aug_copies=args.aug_copies, seed=args.seed, threads=args.threads,
                         crop_copies=args.crop_copies, variants=tuple(args.variants),
                         features_dir=args.features_dir)
    res = SERTrainer(cfg).train()
    print(json.dumps({k: res[k] for k in ("out_dir", "final_model", "comparison_table", "test")}, indent=2))


if __name__ == "__main__":
    main()
