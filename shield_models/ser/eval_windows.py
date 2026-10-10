"""
eval_windows.py
===============
SER v2 accuracy on short windows (the live path scores 0.5 s chunks, but
the model was trained on whole utterances).

For each validation clip the waveform is cut into windows of each length
(hop = half a window, as the live 0.5 s chunks overlap by 0.25 s). Windows
quieter than ``--gate-db`` below the clip's loudest window are dropped —
a stand-in for the live VAD, which never sends silence to SER. Each window
is labelled with its clip's emotion.

Reported per window length (``full`` = whole clip, the training condition):

- window accuracy / macro-F1 (all, RAVDESS, TESS)
- clip accuracy from the mean of a clip's window probabilities
- trigger recall (angry/disgust/fearful windows with score >= threshold) and
  false-trigger rate (other windows with score >= threshold), at the
  deployed T and threshold from ``ser_w2v_meta.json``

CPU only, inference only. Use ``--max-clips`` to subsample.

Usage::

    python -m shield_models.ser.eval_windows --manifest datasets/metadata/ser_manifest.csv \\
        --data-root datasets/raw --windows 0.5 1.0 full --out runs/ser/windows_val.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from shield_models.preprocessing.ser_augment import apply_condition
from shield_models.preprocessing.ser_datasets import (
    LABELS,
    SAMPLE_RATE,
    Clip,
    load_audio,
    read_manifest,
)
from shield_models.ser.evaluation import (
    TRIGGER_INDICES,
    OnnxSER,
    macro_f1,
    softmax,
    subsample,
    trigger_scores,
)

logger = logging.getLogger(__name__)

EXPORTED_DIR = Path(__file__).resolve().parents[1] / "exported"
MIN_SAMPLES = 1_600
DEFAULT_GATE_DB = 25.0

Window = Union[float, str]


def cut_windows(audio: np.ndarray, seconds: Window, gate_db: float = DEFAULT_GATE_DB,
                sample_rate: int = SAMPLE_RATE) -> List[np.ndarray]:
    """Half-overlapping windows of ``seconds`` that pass the energy gate.

    ``"full"`` returns the whole clip. A clip shorter than one window yields
    a single (shorter) window.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if seconds == "full":
        return [audio]
    size = int(round(float(seconds) * sample_rate))
    hop = max(1, size // 2)
    if len(audio) <= size:
        return [audio] if len(audio) >= MIN_SAMPLES else []
    starts = range(0, len(audio) - size + 1, hop)
    windows = [audio[s:s + size] for s in starts]
    rms = np.array([np.sqrt(np.mean(w.astype(np.float64) ** 2)) for w in windows])
    if rms.max() <= 0:
        return []
    keep = 20 * np.log10(np.maximum(rms, 1e-12) / rms.max()) >= -gate_db
    return [w for w, k in zip(windows, keep) if k]


def evaluate(runner: OnnxSER, clips: Sequence[Clip], data_root: Path,
             windows: Sequence[Window], temperature: float, threshold: float,
             condition: str = "clean", gate_db: float = DEFAULT_GATE_DB, seed: int = 0) -> Dict[str, Any]:
    rows: Dict[str, List[Dict[str, Any]]] = {str(w): [] for w in windows}
    for i, clip in enumerate(clips):
        audio = load_audio(Path(data_root) / clip.path)
        audio = apply_condition(audio, condition, np.random.default_rng([seed, i]))
        for w in windows:
            for win in cut_windows(audio, w, gate_db):
                rows[str(w)].append({"clip": i, "corpus": clip.corpus,
                                     "label": LABELS.index(clip.label),
                                     "logits": runner.logits(win)})
    return {w: summarise(r, len(clips), temperature, threshold) for w, r in rows.items()}


def summarise(rows: Sequence[Dict[str, Any]], n_clips: int, temperature: float,
              threshold: float) -> Dict[str, Any]:
    if not rows:
        return {"n_windows": 0}
    labels = np.array([r["label"] for r in rows])
    corpus = np.array([r["corpus"] for r in rows])
    clip_ids = np.array([r["clip"] for r in rows])
    probs = softmax(np.stack([r["logits"] for r in rows]), temperature)
    pred = probs.argmax(1)
    trig = trigger_scores(probs) >= threshold
    is_trig = np.isin(labels, TRIGGER_INDICES)

    out: Dict[str, Any] = {
        "n_windows": int(len(rows)),
        "n_clips": int(n_clips),
        "window_accuracy": float(np.mean(pred == labels)),
        "window_macro_f1": macro_f1(pred, labels),
        "trigger_recall": float(np.mean(trig[is_trig])) if is_trig.any() else None,
        "false_trigger_rate": float(np.mean(trig[~is_trig])) if (~is_trig).any() else None,
        "predicted_distribution": {LABELS[k]: float(np.mean(pred == k)) for k in range(len(LABELS))},
    }
    for name in ("ravdess", "tess"):
        m = corpus == name
        if m.any():
            out[f"window_accuracy_{name}"] = float(np.mean(pred[m] == labels[m]))
            out[f"n_windows_{name}"] = int(m.sum())
    clip_pred, clip_true = [], []
    for cid in np.unique(clip_ids):
        m = clip_ids == cid
        clip_pred.append(int(probs[m].mean(0).argmax()))
        clip_true.append(int(labels[m][0]))
    out["clip_accuracy_mean_prob"] = float(np.mean(np.array(clip_pred) == np.array(clip_true)))
    return out


def _parse_window(value: str) -> Window:
    return "full" if value == "full" else float(value)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="SER v2 accuracy on short windows (validation split).")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw"))
    p.add_argument("--model", type=Path, default=EXPORTED_DIR / "ser_w2v_full_int8.onnx")
    p.add_argument("--meta", type=Path, default=EXPORTED_DIR / "ser_w2v_meta.json")
    p.add_argument("--split", default="val", choices=("val", "train"),
                   help="Never 'test': the test split is reported once, by the training run.")
    p.add_argument("--speakers", nargs="*", default=None, help="Only these speakers (e.g. ravdess_05).")
    p.add_argument("--windows", nargs="+", type=_parse_window, default=[0.5, 1.0, "full"])
    p.add_argument("--condition", default="clean", choices=("clean", "noise10", "mic", "both"))
    p.add_argument("--gate-db", type=float, default=DEFAULT_GATE_DB)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    temperature = float(meta["temperature"][meta["anger_threshold_condition"]])
    threshold = float(meta["anger_threshold"])
    clips = read_manifest(args.manifest, split=args.split)
    if args.speakers:
        clips = [c for c in clips if c.speaker in set(args.speakers)]
    clips = subsample(clips, args.max_clips, args.seed)

    result = {
        "model": args.model.name, "split": args.split, "condition": args.condition,
        "speakers": sorted({c.speaker for c in clips}), "gate_db": args.gate_db,
        "temperature": temperature, "threshold": threshold, "hop": "window / 2",
        "windows": evaluate(OnnxSER(args.model, args.threads), clips, args.data_root, args.windows,
                            temperature, threshold, args.condition, args.gate_db, args.seed),
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
