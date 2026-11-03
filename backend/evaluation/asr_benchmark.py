"""
asr_benchmark.py
────────────────
Compare ASR engines on the frozen live test set (D9; reporting only — never
tune on it): word error rate and per-call model latency of each engine behind
the same ``ASRService`` interface the pipeline uses.

Each clip is transcribed whole, exactly like ``live_eval.py``'s whole-clip
Whisper pass, so WER is comparable with its ``asr_text`` WER. Engines take turns
clip by clip on one thread pool worker (same background load for every
engine), with one warm-up call each, so the numbers are per-call latency
without queueing (the pipeline's
``asr_latency_ms``). Latency is also reported for clips of at most
``PIPELINE_UTTERANCE_MAX_SECONDS`` (the longest window the live path sends).

Engines are ``openai:<size>`` (``WhisperASRService``) or
``faster:<name>`` (``FasterWhisperASRService``, int8), loaded from the offline
cache (``scripts/fetch_models.sh``) when present.

Usage (from ``backend/``)::

    PYTHONPATH=..:. nice -n 10 venv/bin/python -m evaluation.asr_benchmark \\
        [--engines openai:tiny faster:tiny.en faster:base.en] [--threads 4] \\
        [--data DIR] [--out DIR] [--limit N]

Writes ``asr_benchmark.json`` (with per-clip transcripts) and
``asr_benchmark.md`` to ``--out`` (default: the gitignored
``datasets/raw/live_eval/results_asr_benchmark``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from evaluation.live_eval import DEFAULT_DATA_DIR, SAMPLE_RATE, corpus_wer, git_commit, percentiles, validate_dataset

DEFAULT_ENGINES = ("openai:tiny", "faster:tiny.en", "faster:base.en")
# Next to the gitignored recordings: per-clip transcripts never enter git.
DEFAULT_OUT_DIR = DEFAULT_DATA_DIR / "results_asr_benchmark"


def corpus_of(file_name: str) -> str:
    return "crema-d" if file_name.startswith("crema") else "mutox"


def build_service(spec: str, threads: int, executor, cache_dir: Optional[str]):
    """``openai:<size>`` / ``faster:<name>`` → loaded ASRService (offline cache first)."""
    from pipeline.asr_service import FasterWhisperASRService, WhisperASRService  # noqa: PLC0415
    from shield_models.model_cache import resolve_faster_whisper, resolve_whisper  # noqa: PLC0415

    engine, _, name = spec.partition(":")
    if engine == "openai":
        import torch  # noqa: PLC0415

        torch.set_num_threads(threads)
        service = WhisperASRService(resolve_whisper(name, cache_dir), executor=executor)
    elif engine == "faster":
        service = FasterWhisperASRService(
            resolve_faster_whisper(name, cache_dir), executor=executor, cpu_threads=threads
        )
    else:
        raise ValueError(f"unknown engine {engine!r} in {spec!r} (use openai:<size> or faster:<name>)")
    started = time.perf_counter()
    service.load()
    return service, round(time.perf_counter() - started, 2)


def summarise(records: Sequence[dict], max_window_s: float) -> dict:
    ok = [r for r in records if not r["failed"]]
    short = [r for r in ok if r["audio_s"] <= max_window_s]
    audio_s = sum(r["audio_s"] for r in ok)
    return {
        "clips": len(records),
        "failed": len(records) - len(ok),
        "wer": corpus_wer((r["reference"], r["hypothesis"]) for r in records),
        "wer_by_corpus": {
            corpus: corpus_wer((r["reference"], r["hypothesis"]) for r in records if r["corpus"] == corpus)
            for corpus in sorted({r["corpus"] for r in records})
        },
        "guard_rejected": sum(1 for r in ok if r["guard_rejected"]),
        "latency_ms": percentiles([r["latency_ms"] for r in ok]),
        "latency_ms_utterance_sized": percentiles([r["latency_ms"] for r in short]),
        "real_time_factor": round(sum(r["latency_ms"] for r in ok) / 1000.0 / audio_s, 4) if audio_s else None,
    }


async def run_engines(services: dict, clips: Sequence[tuple], guard_config) -> dict[str, list[dict]]:
    """Transcribe every clip with every engine, interleaved clip by clip.

    Interleaving gives every engine the same background load, so the latency
    comparison stays fair on a shared machine even when absolute numbers drift.
    """
    from pipeline.asr_guard import check_transcript  # noqa: PLC0415

    records: dict[str, list[dict]] = {spec: [] for spec in services}
    for service in services.values():
        await service.transcribe(clips[0][1], SAMPLE_RATE)  # warm-up, not timed
    for ann, pcm in clips:
        for spec, service in services.items():
            result = await service.transcribe(pcm, SAMPLE_RATE)
            hypothesis = "" if result.fallback else result.transcript
            records[spec].append({
                "file": ann.file,
                "corpus": corpus_of(ann.file),
                "audio_s": round(len(pcm) / 2 / SAMPLE_RATE, 3),
                "reference": ann.transcript,
                "hypothesis": hypothesis,
                "latency_ms": result.latency_ms,
                "failed": result.fallback,
                "guard_rejected": bool(hypothesis) and check_transcript(result, guard_config) is not None,
            })
    return records


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.1%}"


def format_markdown(report: dict) -> str:
    lines = [
        "# ASR engine benchmark",
        "",
        f"- Data: `{report['data_dir']}` ({report['clips']} clips, whole-clip transcription)",
        f"- Hardware: {report['hardware']}; {report['threads']} threads per call; {report['load_note']}",
        f"- Commit: `{report['commit']}`, {report['timestamp']}",
        "",
        "| engine | WER | WER CREMA-D | WER MuTox | p50 ms | p95 ms | p50 ms (≤ "
        f"{report['max_window_s']:g} s) | p95 ms (≤ {report['max_window_s']:g} s) | RTF | failed | guard-rejected | load s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for spec, s in report["engines"].items():
        lat, short = s["latency_ms"], s["latency_ms_utterance_sized"]
        lines.append(
            f"| {spec} | {_pct(s['wer'])} | {_pct(s['wer_by_corpus'].get('crema-d'))} | "
            f"{_pct(s['wer_by_corpus'].get('mutox'))} | {lat.get('p50', '—')} | {lat.get('p95', '—')} | "
            f"{short.get('p50', '—')} | {short.get('p95', '—')} | {s['real_time_factor']} | "
            f"{s['failed']} | {s['guard_rejected']} | {s['load_seconds']} |"
        )
    return "\n".join(lines) + "\n"


def _load_average() -> str:
    try:
        return "load average " + " ".join(Path("/proc/loadavg").read_text().split()[:3])
    except OSError:
        return "load average unknown"


async def benchmark(args) -> dict:
    from config.settings import settings  # noqa: PLC0415
    from evaluation.decision_latency import _hardware, load_wav  # noqa: PLC0415
    from pipeline.asr_guard import AsrGuardConfig  # noqa: PLC0415

    annotations, issues = validate_dataset(args.data)
    if not annotations:
        raise SystemExit(f"no usable clips in {args.data}: {[i.message for i in issues][:3]}")
    if args.limit:
        annotations = annotations[: args.limit]
    clips = [
        (ann, (np.clip(load_wav(args.data / "clips" / ann.file), -1, 1) * 32767).astype("<i2").tobytes())
        for ann in annotations
    ]
    guard_config = AsrGuardConfig(
        max_compression_ratio=settings.PIPELINE_ASR_MAX_COMPRESSION_RATIO,
        min_avg_logprob=settings.PIPELINE_ASR_MIN_AVG_LOGPROB,
        max_no_speech_prob=settings.PIPELINE_ASR_MAX_NO_SPEECH_PROB,
        max_word_repeats=settings.PIPELINE_ASR_MAX_WORD_REPEATS,
    )
    load_before = _load_average()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-benchmark")
    try:
        services, load_seconds = {}, {}
        for spec in args.engines:
            services[spec], load_seconds[spec] = build_service(
                spec, args.threads, executor, settings.SHIELD_MODELS_CACHE_DIR
            )
        print(f"[asr_benchmark] {', '.join(services)} loaded; transcribing {len(clips)} clips…", flush=True)
        per_clip = await run_engines(services, clips, guard_config)
    finally:
        executor.shutdown(wait=True)
    max_window_s = settings.PIPELINE_UTTERANCE_MAX_SECONDS
    engines = {
        spec: {**summarise(records, max_window_s), "load_seconds": load_seconds[spec]}
        for spec, records in per_clip.items()
    }
    return {
        "data_dir": str(args.data),
        "clips": len(clips),
        "hardware": _hardware(),
        "threads": args.threads,
        "load_note": f"{load_before} before, {_load_average()} after",
        "max_window_s": max_window_s,
        "commit": git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engines": engines,
        "per_clip": per_clip,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare ASR engines (WER, per-call latency) on the live test set.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="Folder with annotations.csv and clips/.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output folder.")
    parser.add_argument("--engines", nargs="+", default=list(DEFAULT_ENGINES),
                        help="openai:<size> and/or faster:<name> (default: %(default)s).")
    parser.add_argument("--threads", type=int, default=4, help="Intra-op threads per call for every engine.")
    parser.add_argument("--limit", type=int, help="Only the first N clips (smoke run).")
    args = parser.parse_args(argv)

    report = asyncio.run(benchmark(args))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "asr_benchmark.json").write_text(json.dumps(report, indent=2))
    markdown = format_markdown(report)
    (args.out / "asr_benchmark.md").write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
