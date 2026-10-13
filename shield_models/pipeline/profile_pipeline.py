"""
profile_pipeline.py
===================
Per-stage profile of the toxicity path: ASR → text cleaning → tokenization → ONNX model →
calibration → fusion/decision. Shows where the time goes so optimization targets the real
bottleneck.

Inputs: the frozen live-style set (audio for ASR, transcripts for the text stages), or
``--audio-dir`` for a dry run. ``--no-asr`` profiles only the text stages on the benchmark
snippets.

Writes ``shield_models/exported/phase2/toxicity_pipeline_profile.json``.

Usage:
    python -m shield_models.pipeline.profile_pipeline
    python -m shield_models.pipeline.profile_pipeline --no-asr
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from shield_models.toxicity.phase2_benchmark import TRANSCRIPT_SNIPPETS
from shield_models.toxicity.phase2_inference import ToxicityInference
from shield_models.pipeline.benchmark_e2e import import_backend, stats
from shield_models.toxicity.metrics import calibrated_probability

OUTPUT_PATH = Path("shield_models/exported/phase2/toxicity_pipeline_profile.json")


def profile_asr(files: List[str], model_size: str) -> Dict:
    import librosa  # noqa: PLC0415
    from faster_whisper import WhisperModel  # noqa: PLC0415

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    model.transcribe(np.zeros(16000, dtype=np.float32), language="en")  # warm-up
    decode, transcribe, transcripts = [], [], []
    for path in files:
        start = time.perf_counter()
        audio, _ = librosa.load(path, sr=16000, mono=True)
        decode.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        segments, _ = model.transcribe(audio, language="en", beam_size=1)
        transcripts.append(" ".join(s.text.strip() for s in segments))
        transcribe.append((time.perf_counter() - start) * 1000.0)
    return {"audio_decode": stats(decode), "asr_transcribe": stats(transcribe), "transcripts": transcripts}


def profile_text(engine: ToxicityInference, texts: List[str], repeats: int) -> Dict:
    """Time each text stage separately (reaches into the runtime's tokenizer and session)."""
    engine.warmup()
    timings: Dict[str, List[float]] = {"clean": [], "tokenize": [], "onnx_run": [], "calibrate": []}
    for _ in range(repeats):
        for text in texts:
            t0 = time.perf_counter()
            cleaned = engine._preprocessor.clean(text)
            t1 = time.perf_counter()
            encoded = engine._tokenizer([cleaned], padding=True, truncation=True,
                                        max_length=engine.max_length, return_tensors="np")
            feeds = {name: encoded[name].astype(np.int64) for name in engine._input_names}
            t2 = time.perf_counter()
            logits = engine._session.run(["logits"], feeds)[0]
            t3 = time.perf_counter()
            calibrated_probability(logits, engine.calibration)
            t4 = time.perf_counter()
            for key, (a, b) in zip(timings, ((t0, t1), (t1, t2), (t2, t3), (t3, t4))):
                timings[key].append((b - a) * 1000.0)
    return {stage: stats(values) for stage, values in timings.items()}


def profile_decision(n: int = 2000) -> Dict:
    backend = import_backend()
    asr_service, decision_engine, _, pipeline_config, ser_service, toxicity_service = backend
    engine, config = decision_engine.DecisionEngine(), pipeline_config.PipelineConfig()
    ser = ser_service.SERResult(emotion="angry", confidence=0.7, triggered=True, latency_ms=0.0)
    asr = asr_service.ASRResult(transcript="shut up", latency_ms=0.0)
    tox = toxicity_service.ToxicityResult(label="toxic", confidence=0.9, latency_ms=0.0)
    samples = []
    for i in range(n):
        start = time.perf_counter()
        engine.decide(session_id=f"p{i}", ser_result=ser, asr_result=asr, toxicity_result=tox, config=config)
        samples.append((time.perf_counter() - start) * 1000.0)
    return stats(samples)


def run(files: Optional[List[str]], asr_model: str, repeats: int, toxicity_model: Optional[str] = None) -> Dict:
    report: Dict = {}
    texts = list(TRANSCRIPT_SNIPPETS)
    if files:
        asr = profile_asr(files, asr_model)
        texts = [t for t in asr.pop("transcripts") if t.strip()] or texts
        report["asr"] = {"model": f"faster-whisper {asr_model} int8", **asr}
    report["toxicity_stages"] = profile_text(ToxicityInference(model_path=toxicity_model), texts, repeats)
    report["decision_engine"] = profile_decision()
    stage_p50 = {f"toxicity.{k}": v["p50_ms"] for k, v in report["toxicity_stages"].items()}
    if "asr" in report:
        stage_p50.update({"asr.audio_decode": report["asr"]["audio_decode"]["p50_ms"],
                          "asr.transcribe": report["asr"]["asr_transcribe"]["p50_ms"]})
    stage_p50["decision_engine"] = report["decision_engine"]["p50_ms"]
    total = sum(stage_p50.values())
    report["share_of_p50"] = {k: round(v / total, 4) for k, v in sorted(stage_p50.items(), key=lambda kv: -kv[1])}
    report["bottleneck"] = next(iter(report["share_of_p50"]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile the toxicity path stage by stage.")
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--asr-model", default="tiny")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--toxicity-model", default=None, help="Defaults to the exported INT8 model.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    files = None
    if not args.no_asr:
        from shield_models.pipeline.benchmark_e2e import audio_files  # noqa: PLC0415
        files = audio_files(args.audio_dir)
    report = run(files, args.asr_model, args.repeats, args.toxicity_model)
    args.output.write_text(json.dumps(report, indent=2))
    for stage, share in report["share_of_p50"].items():
        print(f"{stage:<28}{share:>7.1%}")
    print(f"bottleneck: {report['bottleneck']}")


if __name__ == "__main__":
    main()
