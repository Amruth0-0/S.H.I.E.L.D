"""
vad_validation.py
─────────────────
How much speech each VAD setting passes when the microphone is quiet, measured
on the **validation** splits only (decisions.md D21): RAVDESS/TESS ``val``
(``ser_datasets manifest``) and the CREMA-D validation actors
(``ser_cremad_val.csv``, speakers disjoint from the frozen live test set,
checked by ``live_trigger.load_val_clips``). The frozen 584-clip set is never
read here.

Three studies, one JSON report:

- ``vad``: every clip is levelled so its loudest 0.5 s chunk sits at −20 dBFS
  RMS (``live_trigger.level_gain``, ordinary speech into a laptop mic), then
  scaled by each ``--gains`` value (0, −12, −18, −24 dB) and streamed through a
  fresh detector per clip in live chunking (0.5 s every 0.25 s). The
  reference speech chunks are the levelled clip's chunks at or above the old
  fixed RMS 0.015 (−16.5 dB under its loudest chunk, the ``live_trigger``
  convention). Reported per setting and gain: chunk recall against that
  reference, clips with any speech chunk, and chunks flagged outside the
  reference. False speech is measured on synthetic noise streams (white and
  pink, −60/−50/−40 dBFS RMS, 30 s each) and on the clips with white noise at
  10 dB SNR (``ser_augment`` ``noise10``).
- ``ser``: whether a gain changes SER. 1.5 s windows of a clip subset are
  scored at 0 dB, at −18 dB and after :func:`utils.audio_level.normalize_level`;
  reports the largest change in P(angry|disgust|fearful) and the trigger flips at
  ``PIPELINE_SER_AGGRESSION_THRESHOLD``.
- ``asr``: Whisper (the configured engine, as the live path runs it) on CREMA-D
  validation sentences at each gain, raw and level-normalized; corpus WER.
- ``gate``: the SER gate behind each VAD setting. A clip (one utterance) goes
  to Whisper when any of its speech chunks scores P(angry|disgust|fearful) ≥
  ``PIPELINE_SER_AGGRESSION_THRESHOLD`` on the 1.5 s window. Reports the share
  of calm clips (neutral/happy/sad/surprised) that trigger, and of aggressive
  ones. Logits are computed once per chunk at 0 dB and reused at other gains
  (SER is gain invariant within the ``ser`` study's error).

Usage (from ``backend/``)::

    PYTHONPATH=..:. venv/bin/python -m evaluation.vad_validation \\
        --manifest SER_MANIFEST.csv ../datasets/metadata/ser_cremad_val.csv \\
        --data-root ../datasets/raw --live-annotations ../datasets/raw/live_eval/annotations.csv \\
        --out vad_validation.json [--studies vad ser asr] [--asr-clips 240]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.settings import settings  # noqa: E402
from services.vad import VoiceActivityDetector  # noqa: E402
from utils.audio_level import normalize_level  # noqa: E402

SAMPLE_RATE = 16_000
CHUNK = 8_000   # 0.5 s
HOP = 4_000     # 0.25 s
REFERENCE_RMS = 0.015
NOISE_SECONDS = 30.0


@dataclass(frozen=True)
class VadSetting:
    name: str
    engine: str                 # "webrtc" | "energy"
    mode: int = 3
    ratio: float = 0.1          # WebRTC: share of voiced 20 ms frames
    adaptive: bool = False      # energy: adaptive floor
    min_rms: float = 0.003
    floor_ratio: float = 3.0

    def build(self) -> VoiceActivityDetector:
        settings.VAD_ENERGY_ADAPTIVE = self.adaptive
        settings.VAD_ENERGY_MIN_RMS = self.min_rms
        settings.VAD_ENERGY_FLOOR_RATIO = self.floor_ratio
        return VoiceActivityDetector(self.mode, self.ratio, "auto" if self.engine == "webrtc" else "energy")


def default_settings() -> List[VadSetting]:
    out = [VadSetting("energy_fixed_0.015", "energy")]
    for min_rms in (0.002, 0.003, 0.005):
        for floor_ratio in (2.0, 3.0, 4.0):
            out.append(VadSetting(f"energy_adaptive_min{min_rms}_x{floor_ratio:g}", "energy",
                                  adaptive=True, min_rms=min_rms, floor_ratio=floor_ratio))
    for mode in (0, 1, 2, 3):
        for ratio in (0.1, 0.2, 0.3):
            out.append(VadSetting(f"webrtc_mode{mode}_r{ratio:g}", "webrtc", mode=mode, ratio=ratio))
    return out


# ── Audio helpers ─────────────────────────────────────────────────────────────

def to_pcm(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def chunk_ends(n: int) -> List[int]:
    return list(range(CHUNK, n + 1, HOP))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))) if len(x) else 0.0


def stream(setting: VadSetting, audio: np.ndarray) -> np.ndarray:
    """Speech flag per live chunk of ``audio`` through a fresh detector."""
    vad = setting.build()
    pcm = to_pcm(audio)
    return np.array([vad.is_speech_chunk(pcm[(e - CHUNK) * 2:e * 2])[0] for e in chunk_ends(len(audio))],
                    dtype=bool)


def noise(kind: str, dbfs: float, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    white = rng.standard_normal(n)
    if kind == "pink":
        spectrum = np.fft.rfft(white)
        f = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
        f[0] = f[1]
        white = np.fft.irfft(spectrum / np.sqrt(f), n)
    return (white / rms(white) * 10 ** (dbfs / 20.0)).astype(np.float32)


def load_levelled(clips, data_root: Path) -> List[np.ndarray]:
    from shield_models.preprocessing.ser_datasets import load_audio  # noqa: PLC0415
    from shield_models.ser.live_trigger import level_gain  # noqa: PLC0415

    out = []
    for c in clips:
        audio = load_audio(data_root / c.path)
        out.append((audio * level_gain(audio)).astype(np.float32))
    return out


def gain(audio: np.ndarray, db: float) -> np.ndarray:
    return (audio * np.float32(10 ** (db / 20.0))).astype(np.float32)


# ── Studies ───────────────────────────────────────────────────────────────────

def vad_study(clips, audios: Sequence[np.ndarray], gains: Sequence[float],
              vad_settings: Sequence[VadSetting], seed: int) -> Dict:
    from shield_models.preprocessing.ser_augment import apply_condition  # noqa: PLC0415

    refs = [np.array([rms(a[e - CHUNK:e]) >= REFERENCE_RMS for e in chunk_ends(len(a))], dtype=bool)
            for a in audios]
    rng = np.random.default_rng(seed)
    noisy = [apply_condition(a, "noise10", rng) for a in audios]
    noise_streams = {f"{kind}_{db:g}dBFS": noise(kind, db, NOISE_SECONDS, np.random.default_rng(seed + i))
                     for i, (kind, db) in enumerate((k, d) for k in ("white", "pink") for d in (-60, -50, -40))}
    corpora = sorted({c.corpus for c in clips})
    report: Dict[str, Dict] = {}
    for s in vad_settings:
        row: Dict[str, Dict] = {"gains": {}, "noise10": {}, "noise_false_speech": {}}
        for g in gains:
            flags = [stream(s, gain(a, g)) for a in audios]
            row["gains"][f"{g:g}"] = _recall(flags, refs, clips, corpora)
            row["noise10"][f"{g:g}"] = _recall([stream(s, gain(a, g)) for a in noisy], refs, clips, corpora)
        for name, n in noise_streams.items():
            row["noise_false_speech"][name] = round(float(stream(s, n).mean()), 4)
        report[s.name] = row
        print(f"  {s.name}: recall " + " ".join(
            f"{g}:{v['chunk_recall']:.3f}" for g, v in row["gains"].items())
            + f" | noise FP max {max(row['noise_false_speech'].values()):.3f}", flush=True)
    return report


def _recall(flags, refs, clips, corpora) -> Dict:
    def block(idx):
        ref = sum(int(refs[i].sum()) for i in idx)
        hit = sum(int((flags[i] & refs[i]).sum()) for i in idx)
        outside = sum(int((flags[i] & ~refs[i]).sum()) for i in idx)
        non_ref = sum(int((~refs[i]).sum()) for i in idx)
        return {
            "chunk_recall": round(hit / ref, 4) if ref else None,
            "clips_with_speech": round(sum(1 for i in idx if flags[i].any()) / len(idx), 4),
            "outside_reference": round(outside / non_ref, 4) if non_ref else None,
        }
    out = block(range(len(clips)))
    out["by_corpus"] = {c: block([i for i, cl in enumerate(clips) if cl.corpus == c]) for c in corpora}
    return out


def ser_study(audios: Sequence[np.ndarray], model: Path, n_clips: int) -> Dict:
    from shield_models.ser.evaluation import TRIGGER_INDICES, OnnxSER, softmax  # noqa: PLC0415

    runner = OnnxSER(model)
    threshold = settings.PIPELINE_SER_AGGRESSION_THRESHOLD or 0.5
    window = int(settings.PIPELINE_SER_WINDOW_SECONDS * SAMPLE_RATE)
    step = max(1, len(audios) // n_clips)
    deltas = {"-18dB": [], "normalized_-18dB": []}
    flips = {"-18dB": 0, "normalized_-18dB": 0}
    n = 0
    for a in audios[::step][:n_clips]:
        for e in chunk_ends(len(a))[::2]:
            w = a[max(0, e - window):e]
            if rms(w) < REFERENCE_RMS / 4:
                continue
            p0 = _aggression(runner, softmax, TRIGGER_INDICES, w)
            quiet = gain(w, -18.0)
            normed = np.frombuffer(normalize_level(to_pcm(quiet)), dtype=np.int16).astype(np.float32) / 32768.0
            for key, x in (("-18dB", quiet), ("normalized_-18dB", normed)):
                p = _aggression(runner, softmax, TRIGGER_INDICES, x)
                deltas[key].append(abs(p - p0))
                flips[key] += int((p >= threshold) != (p0 >= threshold))
            n += 1
    return {
        "windows": n, "threshold": threshold,
        "max_abs_delta": {k: round(float(np.max(v)), 5) for k, v in deltas.items()},
        "mean_abs_delta": {k: round(float(np.mean(v)), 5) for k, v in deltas.items()},
        "trigger_flips": flips,
    }


def _aggression(runner, softmax, indices, audio: np.ndarray) -> float:
    # int16 round trip, as the live path hands SER 16-bit PCM.
    x = np.frombuffer(to_pcm(audio), dtype=np.int16).astype(np.float32) / 32768.0
    return float(softmax(runner.logits(x))[list(indices)].max())


GATE_SETTINGS = ("energy_fixed_0.015", "webrtc_mode0_r0.1", "webrtc_mode3_r0.1")
CALM = {"neutral", "happy", "sad", "surprised"}


def gate_study(clips, audios: Sequence[np.ndarray], gains: Sequence[float], model: Path) -> Dict:
    from shield_models.ser.evaluation import TRIGGER_INDICES, OnnxSER, softmax  # noqa: PLC0415

    runner = OnnxSER(model)
    threshold = settings.PIPELINE_SER_AGGRESSION_THRESHOLD or 0.5
    window = int(settings.PIPELINE_SER_WINDOW_SECONDS * SAMPLE_RATE)
    chosen = [s for s in default_settings() if s.name in GATE_SETTINGS]
    flags = {(s.name, g): [stream(s, gain(a, g)) for a in audios] for s in chosen for g in gains}
    scores = []
    for a in audios:
        scores.append(np.array([_aggression(runner, softmax, TRIGGER_INDICES, a[max(0, e - window):e])
                                for e in chunk_ends(len(a))]))
    out: Dict[str, Dict] = {}
    for (name, g), fl in flags.items():
        fired = [bool(np.any(sc[f] >= threshold)) for sc, f in zip(scores, fl)]
        calm = [f for f, c in zip(fired, clips) if c.label in CALM]
        aggr = [f for f, c in zip(fired, clips) if c.label not in CALM]
        out.setdefault(name, {})[f"{g:g}"] = {
            "calm_trigger": round(float(np.mean(calm)), 4) if calm else None,
            "aggressive_trigger": round(float(np.mean(aggr)), 4) if aggr else None,
            "speech_chunks": int(sum(int(f.sum()) for f in fl)),
        }
        print(f"  gate {name} {g:g} dB: {out[name][f'{g:g}']}", flush=True)
    return {"threshold": threshold, "window_s": settings.PIPELINE_SER_WINDOW_SECONDS, "results": out}


def asr_study(clips, audios: Sequence[np.ndarray], gains: Sequence[float], n_clips: int) -> Dict:
    from evaluation.live_eval import corpus_wer  # noqa: PLC0415
    from evaluation.public_test_set import CREMAD_SENTENCES  # noqa: PLC0415
    from pipeline.factory import build_runtime_from_settings  # noqa: PLC0415

    picked = [(c, a) for c, a in zip(clips, audios) if c.corpus == "cremad"]
    picked = picked[::max(1, len(picked) // n_clips)][:n_clips]
    os.environ.setdefault("PIPELINE_MODE", "real")
    runtime = build_runtime_from_settings()
    if not runtime.ready:
        raise RuntimeError(f"Pipeline not ready: {runtime.failure_summary()}")

    async def run() -> Dict:
        out: Dict[str, Dict] = {}
        for g in gains:
            for normalized in (False, True):
                pairs, rejected = [], 0
                for c, a in picked:
                    pcm = to_pcm(gain(a, g))
                    if normalized:
                        pcm = normalize_level(pcm, settings.PIPELINE_INPUT_TARGET_DBFS,
                                              settings.PIPELINE_INPUT_MAX_GAIN_DB)
                    result = await runtime.pipeline.transcribe(pcm, SAMPLE_RATE)
                    rejected += int(result.fallback)
                    text = "" if result.fallback else result.transcript
                    pairs.append((CREMAD_SENTENCES[re.split(r"_", Path(c.path).stem)[1]], text))
                key = f"{g:g}dB{'_normalized' if normalized else ''}"
                out[key] = {"wer": round(corpus_wer(pairs), 4), "rejected_or_failed": rejected}
                print(f"  ASR {key}: WER {out[key]['wer']:.3f}, rejected {rejected}", flush=True)
        return out

    try:
        return {"clips": len(picked), "engine": settings.ASR_ENGINE, "results": asyncio.run(run())}
    finally:
        if runtime.executor is not None:
            runtime.executor.shutdown(wait=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from shield_models.ser.live_trigger import load_val_clips  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", type=Path, nargs="+", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--live-annotations", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gains", type=float, nargs="+", default=[0.0, -12.0, -18.0, -24.0])
    p.add_argument("--studies", nargs="+", default=["vad", "ser", "asr", "gate"],
                   choices=("vad", "ser", "asr", "gate"))
    p.add_argument("--ser-model", type=Path, default=REPO_ROOT / "shield_models/exported/ser_w2v_full_int8.onnx")
    p.add_argument("--ser-clips", type=int, default=120)
    p.add_argument("--asr-clips", type=int, default=240)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    clips = load_val_clips(args.manifest, args.live_annotations)
    print(f"{len(clips)} validation clips: "
          + ", ".join(f"{c} {sum(1 for x in clips if x.corpus == c)}" for c in sorted({x.corpus for x in clips})))
    audios = load_levelled(clips, args.data_root)
    report: Dict = {"clips": len(clips), "gains_db": args.gains, "reference_rms": REFERENCE_RMS}
    if "vad" in args.studies:
        report["vad"] = vad_study(clips, audios, args.gains, default_settings(), args.seed)
    if "ser" in args.studies:
        report["ser"] = ser_study(audios, args.ser_model, args.ser_clips)
        print(f"  SER: {report['ser']}")
    if "asr" in args.studies:
        report["asr"] = asr_study(clips, audios, args.gains, args.asr_clips)
    if "gate" in args.studies:
        report["gate"] = gate_study(clips, audios, args.gains, args.ser_model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
