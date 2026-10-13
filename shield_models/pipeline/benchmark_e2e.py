"""
benchmark_e2e.py
================
End-to-end latency (speech in → moderation decision out) for the toxicity path of the real
backend pipeline, plus verification of the graceful fallback.

Runs ``backend/pipeline/moderation_pipeline.ModerationPipeline`` with:
  - ASR:      FasterWhisperASRService (faster-whisper, INT8, warm-loaded)
  - Toxicity: RealToxicityInference (rebuilt ONNX INT8 model, warm-loaded)
  - SER:      a stub that always triggers at the SER trigger threshold. SER is out of scope for
              this issue, so every clip takes the full ASR → toxicity → fusion → action path
              (the worst case for latency).

For each concurrency level, clips are processed as that many simultaneous sessions, and
p50/p95/max are reported for ASR, toxicity, and end-to-end. The fallback check swaps in a
toxicity service that hangs and one that crashes, and asserts every decision is
``flag_for_review`` within the configured timeout.

Writes ``shield_models/exported/phase2/toxicity_e2e_benchmark.json``.

Usage:
    python -m shield_models.pipeline.benchmark_e2e                     # frozen live-style set
    python -m shield_models.pipeline.benchmark_e2e --audio-dir some/wavs   # dry run on any wavs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
OUTPUT_PATH = REPO_ROOT / "shield_models" / "exported" / "toxicity_e2e_benchmark.json"
SAMPLE_RATE = 16000


def import_backend():
    """Make the backend package importable (it uses top-level ``app`` / ``pipeline`` imports)."""
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from pipeline import asr_service, decision_engine, moderation_pipeline, pipeline_config  # noqa: PLC0415
    from pipeline import ser_service, toxicity_service  # noqa: PLC0415
    return asr_service, decision_engine, moderation_pipeline, pipeline_config, ser_service, toxicity_service


def load_pcm(path: str) -> bytes:
    import librosa  # noqa: PLC0415

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def audio_files(audio_dir: Path | None) -> List[str]:
    if audio_dir is not None:
        return sorted(str(p) for p in audio_dir.glob("*.wav"))
    from shield_models.live_eval.freeze_live_set import load_live_set  # noqa: PLC0415

    return load_live_set()["audio_path"].tolist()


def stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()), "mean_ms": float(arr.mean()), "n": int(arr.size)}


def build_pipeline(backend, toxicity, asr, config):
    asr_service, decision_engine, moderation_pipeline, _, ser_service, _ = backend

    class TriggeringSER(ser_service.SERInference):
        """SER is out of scope: always forward to ASR at the trigger threshold."""

        async def predict(self, pcm_bytes, sample_rate, trigger_threshold=None):
            confidence = config.ser_trigger_threshold
            return ser_service.SERResult(emotion="angry", confidence=confidence, triggered=True, latency_ms=0.0)

    return moderation_pipeline.ModerationPipeline(ser=TriggeringSER(), asr=asr, toxicity=toxicity,
                                                  engine=decision_engine.DecisionEngine(), config=config)


async def run_sessions(pipeline, clips: List[bytes], concurrency: int) -> Dict:
    e2e, asr, tox, actions = [], [], [], []

    async def one(i: int, pcm: bytes) -> None:
        start = time.perf_counter()
        decision = await pipeline.process(pcm, session_id=f"bench_{i}", sample_rate=SAMPLE_RATE,
                                          rolling_pcm_window=pcm)
        e2e.append((time.perf_counter() - start) * 1000.0)
        asr.append(decision.asr_latency_ms)
        tox.append(decision.toxicity_latency_ms)
        actions.append(decision.action)

    for offset in range(0, len(clips), concurrency):
        batch = clips[offset:offset + concurrency]
        await asyncio.gather(*(one(offset + i, pcm) for i, pcm in enumerate(batch)))
    return {"concurrency": concurrency, "end_to_end": stats(e2e), "asr": stats(asr), "toxicity": stats(tox),
            "actions": {a: actions.count(a) for a in set(actions)}}


async def verify_fallback(backend, asr, config, clip: bytes) -> Dict:
    *_, toxicity_service = backend
    timeout = config.toxicity_timeout_seconds

    class HangingToxicity(toxicity_service.ToxicityInference):
        async def classify(self, text):
            await asyncio.sleep(timeout * 10)

    class CrashingToxicity(toxicity_service.ToxicityInference):
        async def classify(self, text):
            raise RuntimeError("simulated model crash")

    results = {}
    for name, service in (("hanging", HangingToxicity()), ("crashing", CrashingToxicity())):
        pipeline = build_pipeline(backend, service, asr, config)
        start = time.perf_counter()
        decision = await pipeline.process(clip, session_id=f"fallback_{name}", sample_rate=SAMPLE_RATE,
                                          rolling_pcm_window=clip)
        elapsed = (time.perf_counter() - start) * 1000.0
        results[name] = {"action": decision.action, "elapsed_ms": elapsed,
                         "passed": decision.action == "flag_for_review"
                         and elapsed < (timeout * 1000 + decision.asr_latency_ms + 500)}
    results["timeout_seconds"] = timeout
    results["passed"] = all(r["passed"] for r in results.values() if isinstance(r, dict))
    return results


def load_asr(asr_service, asr_model: str):
    """faster-whisper by model size; ``mock`` exercises the plumbing without downloading Whisper."""
    if asr_model == "mock":
        service = asr_service.MockASRService(forced_transcript="shut up you useless idiot")
        service.warmup = lambda: None
        return service
    return asr_service.FasterWhisperASRService(asr_model)


async def benchmark(files: List[str], concurrency_levels: Sequence[int], asr_model: str,
                    toxicity_model: str | None = None) -> Dict:
    backend = import_backend()
    asr_service, _, _, pipeline_config, _, toxicity_service = backend

    load_start = time.perf_counter()
    toxicity, asr = await asyncio.gather(
        asyncio.to_thread(toxicity_service.RealToxicityInference, toxicity_model),
        asyncio.to_thread(load_asr, asr_service, asr_model))
    await asyncio.gather(asyncio.to_thread(toxicity.warmup), asyncio.to_thread(asr.warmup))
    warm_load_ms = (time.perf_counter() - load_start) * 1000.0

    config = pipeline_config.PipelineConfig()
    if toxicity.fusion_toxic_threshold is not None:
        config.fusion_toxic_threshold = toxicity.fusion_toxic_threshold
    pipeline = build_pipeline(backend, toxicity, asr, config)
    clips = [load_pcm(f) for f in files]

    first_start = time.perf_counter()
    await pipeline.process(clips[0], session_id="first_request", sample_rate=SAMPLE_RATE, rolling_pcm_window=clips[0])
    first_request_ms = (time.perf_counter() - first_start) * 1000.0

    return {
        "n_clips": len(clips),
        "asr_model": asr_model if asr_model == "mock" else f"faster-whisper {asr_model} int8",
        "audio_seconds": {"mean": float(np.mean([len(c) / 2 / SAMPLE_RATE for c in clips]))},
        "startup": {"concurrent_warm_load_ms": warm_load_ms, "first_request_after_warmup_ms": first_request_ms},
        "by_concurrency": [await run_sessions(pipeline, clips, c) for c in concurrency_levels],
        "fallback": await verify_fallback(backend, asr, config, clips[0]),
        "note": "SER stubbed to always trigger (out of scope); every clip takes the full toxicity path.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end latency of the toxicity path.")
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--asr-model", default="tiny", help="faster-whisper size, or 'mock'.")
    parser.add_argument("--toxicity-model", default=None, help="Defaults to the exported INT8 model.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    report = asyncio.run(benchmark(audio_files(args.audio_dir), args.concurrency, args.asr_model,
                                   args.toxicity_model))
    args.output.write_text(json.dumps(report, indent=2))
    for level in report["by_concurrency"]:
        e2e = level["end_to_end"]
        print(f"concurrency {level['concurrency']}: e2e p50 {e2e['p50_ms']:.0f} ms, p95 {e2e['p95_ms']:.0f} ms | "
              f"toxicity p95 {level['toxicity']['p95_ms']:.1f} ms | asr p95 {level['asr']['p95_ms']:.0f} ms")
    print(f"fallback verified: {report['fallback']['passed']}")


if __name__ == "__main__":
    main()
