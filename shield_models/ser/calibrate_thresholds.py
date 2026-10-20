"""
calibrate_thresholds.py
=======================
Fit the SER v2 temperature(s) and the aggression trigger threshold on the
**validation split only**, and write ``thresholds.json``.

Recipe (as recorded in ``shield_models/ser/docs/decisions_log_entry.md`` §5):

1. Score every validation clip with the exported ONNX under two conditions:
   ``clean`` and ``degraded`` (= ``both``: cheap-mic model + 10 dB white noise).
2. Fit one temperature per condition by minimising validation NLL.
3. The live path cannot tell clean from degraded audio and runs at the
   ``degraded`` temperature. By default that temperature is held at
   T = 1.0 (``--degraded-temperature fixed``) because a validation-fitted
   degraded T did not transfer in the original run; ``fit`` uses the fitted one.
4. At the deployed temperature, sweep thresholds 0.05..0.95 (step 0.05) on the
   live trigger score ``max P(angry, disgust, fearful)`` against the truth
   "label is angry, disgust or fearful", over clean + degraded clips pooled,
   and keep the **highest** threshold within 0.005 F1 of the best.

The frozen live test set (``datasets/raw/live_eval*``: CREMA-D + MuTox +
team recordings) and the ``test`` split are refused.

``thresholds.json`` keys read by ``shield_models/pipeline/thresholds.py``:
``anger_threshold`` and ``ser_temperature``. Existing keys of an ``--out``
file (``fusion_theta``, ``toxicity_temperature``) are kept. The live SER
reads its calibration from ``ser_w2v_meta.json``; pass ``--update-meta`` to
write the result there as well.

Usage::

    python -m shield_models.ser.calibrate_thresholds \\
        --manifest datasets/metadata/ser_manifest.csv --data-root datasets/raw \\
        --model shield_models/exported/ser_w2v_full_int8.onnx --out runs/ser/thresholds.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from shield_models.preprocessing.ser_augment import apply_condition
from shield_models.preprocessing.ser_datasets import (
    LABELS,
    Clip,
    file_sha256,
    load_audio,
    read_manifest,
)
from shield_models.ser.evaluation import (
    ANGRY_INDEX,
    TRIGGER_EMOTIONS,
    TRIGGER_INDICES,
    OnnxSER,
    assert_tuning_split,
    choose_threshold,
    ece,
    fit_temperature,
    label_indices,
    macro_f1,
    nll,
    softmax,
    subsample,
    trigger_scores,
)

logger = logging.getLogger(__name__)

EXPORTED_DIR = Path(__file__).resolve().parents[1] / "exported"
DEFAULT_MODEL = EXPORTED_DIR / "ser_w2v_full_int8.onnx"
# meta condition name → augmentation condition applied to the audio
CONDITION_AUDIO = {"clean": "clean", "degraded": "both"}
DEPLOY_CONDITION = "degraded"


def score_clips(runner: OnnxSER, clips: Sequence[Clip], data_root: Path,
                audio_condition: str, seed: int = 0) -> np.ndarray:
    """``(len(clips), n_outputs)`` logits for whole clips under one ``ser_augment`` condition."""
    rows = []
    for i, clip in enumerate(clips):
        audio = load_audio(Path(data_root) / clip.path)
        rng = np.random.default_rng([seed, i])
        rows.append(runner.logits(apply_condition(audio, audio_condition, rng)))
    return np.stack(rows) if rows else np.zeros((0, len(LABELS)))


def calibrate(logits: Dict[str, np.ndarray], labels: np.ndarray,
              degraded_temperature: str = "fixed") -> Dict[str, Any]:
    """Temperatures + trigger threshold from per-condition validation logits.

    Args:
        logits: ``{"clean": (N, 7), "degraded": (N, 7)}``.
        labels: ``(N,)`` label indices (``LABELS`` order).
        degraded_temperature: ``"fixed"`` (T = 1.0) or ``"fit"``.
    """
    if degraded_temperature not in ("fixed", "fit"):
        raise ValueError("degraded_temperature must be 'fixed' or 'fit'")
    fitted = {c: fit_temperature(z, labels) for c, z in logits.items()}
    temperature = dict(fitted)
    if degraded_temperature == "fixed":
        temperature[DEPLOY_CONDITION] = 1.0

    t_deploy = temperature[DEPLOY_CONDITION]
    pooled = np.concatenate([logits[c] for c in logits])
    pooled_labels = np.concatenate([labels] * len(logits))
    probs = softmax(pooled, t_deploy)
    is_trigger = np.isin(pooled_labels, TRIGGER_INDICES)
    trigger = choose_threshold(trigger_scores(probs), is_trigger)
    angry_only = choose_threshold(probs[:, ANGRY_INDEX], pooled_labels == ANGRY_INDEX)

    metrics = {}
    for c, z in logits.items():
        p1, pt = softmax(z, 1.0), softmax(z, temperature[c])
        metrics[c] = {
            "accuracy": float(np.mean(p1.argmax(1) == labels)),
            "macro_f1": macro_f1(p1.argmax(1), labels),
            "nll_T1": nll(z, labels, 1.0), "nll_T": nll(z, labels, temperature[c]),
            "ece_T1": ece(p1, labels), "ece_T": ece(pt, labels),
        }
    return {
        "temperature": temperature,
        "temperature_fitted": fitted,
        "degraded_temperature_policy": degraded_temperature,
        "deploy_condition": DEPLOY_CONDITION,
        "trigger_emotions": list(TRIGGER_EMOTIONS),
        "anger_threshold": trigger["threshold"],
        "threshold_selection": trigger,
        "angry_only_selection": {k: v for k, v in angry_only.items() if k != "curve"},
        "metrics": metrics,
    }


def write_thresholds(result: Dict[str, Any], out: Path, provenance: Dict[str, Any]) -> Path:
    """Write/merge ``thresholds.json``; keys owned by other models are preserved."""
    out = Path(out)
    data: Dict[str, Any] = {}
    if out.exists():
        data = json.loads(out.read_text(encoding="utf-8"))
    data["anger_threshold"] = result["anger_threshold"]
    data["ser_temperature"] = result["temperature"][result["deploy_condition"]]
    data["ser_calibration"] = {**provenance, **result}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out


def update_meta(meta_path: Path, result: Dict[str, Any]) -> Path:
    """Write temperatures, threshold and its condition into ``ser_w2v_meta.json``."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    meta["temperature"] = {k: float(v) for k, v in result["temperature"].items()}
    meta["anger_threshold"] = float(result["anger_threshold"])
    meta["anger_threshold_condition"] = result["deploy_condition"]
    Path(meta_path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return Path(meta_path)


def run(manifest: Path, data_root: Path, model: Path, out: Path,
        degraded_temperature: str = "fixed", max_clips: Optional[int] = None,
        seed: int = 0, meta: Optional[Path] = None) -> Dict[str, Any]:
    clips = subsample(read_manifest(manifest, split="val"), max_clips, seed)
    if not clips:
        raise ValueError(f"No validation clips in {manifest}.")
    assert_tuning_split(clips, "val")
    runner = OnnxSER(model)
    labels = label_indices(clips)
    logits = {c: score_clips(runner, clips, data_root, a, seed) for c, a in CONDITION_AUDIO.items()}
    result = calibrate(logits, labels, degraded_temperature)
    provenance = {
        "split": "val",
        "n_clips": len(clips),
        "n_clips_by_corpus": {k: sum(c.corpus == k for c in clips) for k in ("ravdess", "tess")},
        "manifest": str(manifest),
        "manifest_sha256": file_sha256(manifest),
        "model": Path(model).name,
        "model_sha256": file_sha256(model),
        "seed": seed,
    }
    write_thresholds(result, out, provenance)
    if meta is not None:
        update_meta(meta, result)
    return {**provenance, **result}


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Fit SER temperature + trigger threshold on validation.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw"))
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True, help="thresholds.json to write or merge into.")
    p.add_argument("--degraded-temperature", choices=("fixed", "fit"), default="fixed")
    p.add_argument("--max-clips", type=int, default=None, help="Stratified subsample (CPU budget).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--update-meta", type=Path, default=None, help="Also write into this ser_w2v_meta.json.")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    res = run(args.manifest, args.data_root, args.model, args.out, args.degraded_temperature,
              args.max_clips, args.seed, args.update_meta)
    sel = res["threshold_selection"]["chosen"]
    print(json.dumps({
        "out": str(args.out), "n_clips": res["n_clips"], "temperature": res["temperature"],
        "temperature_fitted": res["temperature_fitted"], "anger_threshold": res["anger_threshold"],
        "at_threshold": {k: round(v, 4) for k, v in sel.items()},
        "metrics": res["metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
