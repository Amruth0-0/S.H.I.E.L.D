"""
decision_latency.py
───────────────────
End-to-end decision-latency benchmark for choosing the delay-buffer length.

It streams audio through the real ``/ws/audio`` path exactly as the native
shell does — ``[uint32 LE seq][16 kHz mono i16 PCM]`` frames of 250 ms, paced
in real time — and records when each ``chunk_decision`` arrives. That time is
compared against the shell's delay buffer: slot ``s`` is released for playback
about ``buffer`` seconds after it was captured, so a decision for slots
``[a, b]`` received at ``r`` can still silence slot ``s`` only if
``sent(s) + buffer > r``.

The latency reported here is wall-clock time from the end of the decision's
last slot to its arrival, so it includes queueing in the inference worker, not
just model time (``latency_analysis.py`` reads model time from logs).

Early decisions from partial transcripts (``"partial": true``, D23) are kept
out of the latency and in-time figures, which stay per whole-utterance
decision. They count in two extra shares: per utterance (every decision with
the same first slot), the share of its slots that some decision reached while
still buffered; and the same over masked or muted utterances, counting only
mask / mute decisions (the share of a flagged range the shell could silence).

Usage (from ``backend/``, models fetched with ``git lfs pull``)::

    PYTHONPATH=..:. venv/bin/python -m evaluation.decision_latency --wav clip.wav
    PYTHONPATH=..:. venv/bin/python -m evaluation.decision_latency --synthetic 20 --output latency.json

A clip only produces decisions where the emotion model triggers (angry,
disgusted or fearful speech). ``--synthetic N`` streams 1 s of quiet noise and
then N s of loud noise, which triggers on the current model — useful for a
quick hardware check, not for paper numbers.

The backend runs in-process on 127.0.0.1 with a throwaway SQLite database and
random secrets; nothing is written to ``shield.db``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import secrets
import socket
import struct
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

SAMPLE_RATE = 16_000
SLOT_SECONDS = 0.25
SLOT_SAMPLES = int(SAMPLE_RATE * SLOT_SECONDS)
DEFAULT_BUFFERS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
IN_TIME_TARGET = 0.95  # share of decisions that must reach the shell in time


# ── Analysis (pure, unit-tested) ───────────────────────────────────────────────

@dataclass
class Decision:
    """One ``chunk_decision`` as observed by the client."""

    start_slot: int
    end_slot: int
    action: str
    received_at: float
    """Monotonic receipt time, same clock as the slot send times."""
    pipeline_ms: Optional[float] = None
    """Model/pipeline time reported by the matching moderation_event."""
    partial: bool = False
    """Early decision from a partial transcript (D23)."""


@dataclass
class BufferOutcome:
    buffer_s: float
    in_time_pct: float
    """Decisions whose last slot was still buffered on arrival."""
    mean_muteable_pct: float
    """Average share of each decision's slots still buffered on arrival."""
    utterance_muteable_pct: Optional[float] = None
    """Average share of each utterance's slots that some decision for it reached in time (D23)."""
    flagged_muteable_pct: Optional[float] = None
    """The same over masked / muted utterances, counting only mask / mute decisions."""


@dataclass
class LatencyReport:
    decisions: int
    partial_decisions: int = 0
    flagged_utterances: int = 0
    latency_ms: dict = field(default_factory=dict)
    pipeline_ms: dict = field(default_factory=dict)
    buffers: list = field(default_factory=list)
    recommended_buffer_s: Optional[float] = None
    note: str = ""


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return math.nan
    return float(np.percentile(np.asarray(values, dtype=float), q))


def _summary(values: Sequence[float]) -> dict:
    if not values:
        return {}
    return {
        "p50": round(percentile(values, 50), 1),
        "p95": round(percentile(values, 95), 1),
        "max": round(max(values), 1),
        "mean": round(float(np.mean(values)), 1),
    }


def decision_latency_s(decision: Decision, sent_at: dict[int, float]) -> float:
    """Seconds from the end of the decision's last slot to its arrival."""
    return decision.received_at - sent_at[decision.end_slot]


def muteable_fraction(decision: Decision, sent_at: dict[int, float], buffer_s: float) -> float:
    """Share of the decision's slots still in the delay buffer when it arrived."""
    slots = [s for s in range(decision.start_slot, decision.end_slot + 1) if s in sent_at]
    if not slots:
        return 0.0
    held = sum(1 for s in slots if sent_at[s] + buffer_s > decision.received_at)
    return held / len(slots)


def utterance_muteable_fraction(group: Sequence[Decision], sent_at: dict[int, float], buffer_s: float) -> float:
    """Share of an utterance's slots that at least one of its decisions reached while still buffered.

    ``group`` holds every decision for one utterance window (the same first
    slot): the final one and any earlier partial ones (D23).  With one decision
    per utterance this equals :func:`muteable_fraction`.
    """
    slots = [s for s in range(min(d.start_slot for d in group), max(d.end_slot for d in group) + 1)
             if s in sent_at]
    if not slots:
        return 0.0
    held = sum(
        1 for s in slots
        if any(d.start_slot <= s <= d.end_slot and sent_at[s] + buffer_s > d.received_at for d in group)
    )
    return held / len(slots)


def group_by_utterance(decisions: Sequence[Decision]) -> list[list[Decision]]:
    """Decisions grouped by their first slot (one group per utterance window)."""
    groups: dict[int, list[Decision]] = {}
    for d in decisions:
        groups.setdefault(d.start_slot, []).append(d)
    return list(groups.values())


def analyze(
    decisions: Sequence[Decision],
    sent_at: dict[int, float],
    buffers: Iterable[float] = DEFAULT_BUFFERS,
) -> LatencyReport:
    """Summarise latency and, per buffer length, how many decisions arrive in time.

    ``sent_at[s]`` is when slot ``s`` finished (its frame was sent), which is
    when the shell puts it in the delay buffer; the shell plays it about
    ``buffer`` seconds later.
    """
    every = [d for d in decisions if d.end_slot in sent_at]
    # Latency and in-time figures stay per whole-utterance decision, comparable
    # across settings; partials (D23) count in the per-utterance mutable share.
    usable = [d for d in every if not d.partial]
    report = LatencyReport(decisions=len(usable), partial_decisions=len(every) - len(usable))
    if not usable:
        report.note = "No decisions observed: the clip never triggered the emotion model."
        return report
    groups = group_by_utterance(every)
    flagged = [[d for d in g if d.action in ("mask", "mute")] for g in groups]
    flagged = [g for g in flagged if g]
    report.flagged_utterances = len(flagged)

    latencies_s = [decision_latency_s(d, sent_at) for d in usable]
    report.latency_ms = _summary([l * 1000.0 for l in latencies_s])
    report.pipeline_ms = _summary([d.pipeline_ms for d in usable if d.pipeline_ms is not None])

    for buffer_s in sorted(buffers):
        in_time = sum(1 for l in latencies_s if l < buffer_s) / len(usable)
        muteable = float(np.mean([muteable_fraction(d, sent_at, buffer_s) for d in usable]))
        utterance = float(np.mean([utterance_muteable_fraction(g, sent_at, buffer_s) for g in groups]))
        flagged_share = (
            round(100.0 * float(np.mean([utterance_muteable_fraction(g, sent_at, buffer_s) for g in flagged])), 1)
            if flagged else None
        )
        report.buffers.append(BufferOutcome(
            buffer_s=buffer_s,
            in_time_pct=round(100.0 * in_time, 1),
            mean_muteable_pct=round(100.0 * muteable, 1),
            utterance_muteable_pct=round(100.0 * utterance, 1),
            flagged_muteable_pct=flagged_share,
        ))
        if report.recommended_buffer_s is None and in_time >= IN_TIME_TARGET:
            report.recommended_buffer_s = buffer_s

    if report.recommended_buffer_s is None:
        report.note = (
            f"No tested buffer delivers {IN_TIME_TARGET:.0%} of decisions in time; "
            "test longer buffers or a faster machine."
        )
    if len(usable) < 20:
        report.note = (report.note + " " if report.note else "") + (
            f"Only {len(usable)} decisions: use a longer clip before quoting these numbers."
        )
    return report


def format_report(report: LatencyReport, hardware: str = "") -> str:
    lines = ["Decision latency (end of flagged audio -> decision at the shell)"]
    if hardware:
        lines.append(f"Hardware: {hardware}")
    lines.append(f"Decisions: {report.decisions} (+ {report.partial_decisions} early partial); "
                 f"masked or muted utterances: {report.flagged_utterances}")
    if report.latency_ms:
        l = report.latency_ms
        lines.append(f"Latency ms: p50 {l['p50']}  p95 {l['p95']}  max {l['max']}")
    if report.pipeline_ms:
        p = report.pipeline_ms
        lines.append(f"Pipeline ms (model time only): p50 {p['p50']}  p95 {p['p95']}")
    if report.buffers:
        lines.append("")
        lines.append("Buffer   In time   Avg. range still muteable   per utterance   masked/muted utterances")
        for b in report.buffers:
            flagged = f"{b.flagged_muteable_pct:>6.1f}%" if b.flagged_muteable_pct is not None else "     –"
            lines.append(f"{b.buffer_s:>4.2f} s   {b.in_time_pct:>6.1f}%   {b.mean_muteable_pct:>6.1f}%"
                         f"                     {b.utterance_muteable_pct:>6.1f}%         {flagged}")
    if report.recommended_buffer_s is not None:
        lines.append(f"\nSmallest buffer with >= {IN_TIME_TARGET:.0%} in time: {report.recommended_buffer_s:.2f} s")
    if report.note:
        lines.append(f"\nNote: {report.note}")
    return "\n".join(lines)


# ── Audio sources ──────────────────────────────────────────────────────────────

def synthetic_clip(loud_seconds: float, seed: int = 0) -> np.ndarray:
    """1 s of quiet noise, then ``loud_seconds`` of loud noise (float32, 16 kHz)."""
    rng = np.random.default_rng(seed)
    quiet = rng.standard_normal(SAMPLE_RATE) * 0.02
    loud = rng.standard_normal(int(loud_seconds * SAMPLE_RATE)) * 0.4
    return np.clip(np.concatenate([quiet, loud]), -1.0, 1.0).astype(np.float32)


def load_wav(path: Path) -> np.ndarray:
    """Load any soundfile-readable clip as 16 kHz mono float32."""
    import soundfile as sf  # noqa: PLC0415

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa  # noqa: PLC0415

        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def to_frames(audio: np.ndarray) -> list[bytes]:
    """Cut into 250 ms i16 frames (the last partial frame is dropped)."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    n = len(pcm) // SLOT_SAMPLES
    return [pcm[i * SLOT_SAMPLES:(i + 1) * SLOT_SAMPLES].tobytes() for i in range(n)]


# ── Live run against an in-process backend ─────────────────────────────────────

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _prepare_env() -> None:
    """Throwaway DB and random secrets, set before the app is imported."""
    tmp = Path(tempfile.mkdtemp(prefix="shield-latency-"))
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{tmp / 'bench.db'}"
    os.environ.setdefault("JWT_SECRET_KEY", secrets.token_urlsafe(48))
    os.environ.setdefault("AUTH_SECRET_TOKEN", secrets.token_urlsafe(24))
    os.environ.setdefault("PIPELINE_MODE", "real")


def _start_server(port: int):
    import uvicorn  # noqa: PLC0415

    from app.main import app  # noqa: PLC0415

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("backend did not start")
        time.sleep(0.05)
    return server, thread


async def _stream(port: int, frames: list[bytes], drain_s: float, ready_timeout_s: float):
    import httpx  # noqa: PLC0415
    import websockets  # noqa: PLC0415

    base = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(base_url=base, timeout=30) as http:
        deadline = time.monotonic() + ready_timeout_s
        while True:  # first readiness call loads the models
            r = await http.get("/health/ready", timeout=ready_timeout_s)
            if r.status_code == 200:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"models not ready: {r.text[:300]}")
            await asyncio.sleep(1)
        user = f"latency_{uuid.uuid4().hex[:8]}"
        password = secrets.token_urlsafe(16)
        (await http.post("/auth/register", json={"username": user, "password": password})).raise_for_status()
        login = (await http.post("/auth/login", json={"username": user, "password": password})).json()
        token = login["tokens"]["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        session_id = (await http.post("/sessions", headers=headers)).json()["session_id"]

    sent_at: dict[int, float] = {}
    decisions: list[Decision] = []
    pipeline_by_chunk: dict[str, float] = {}
    chunk_of_decision: list[str] = []
    shown = {"transcript_messages": 0, "transcripts_with_text": 0, "moderation_events_with_text": 0}

    url = f"ws://127.0.0.1:{port}/ws/audio/{session_id}?token={token}"
    async with websockets.connect(url, max_size=None) as ws:
        hello = json.loads(await ws.recv())
        if hello.get("type") != "connection_established":
            raise RuntimeError(f"unexpected first message: {hello}")

        async def receive() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "chunk_decision":
                    decisions.append(Decision(
                        start_slot=int(msg["start_chunk_idx"]),
                        end_slot=int(msg["end_chunk_idx"]),
                        action=str(msg["action"]),
                        received_at=time.monotonic(),
                        partial=bool(msg.get("partial", False)),
                    ))
                    chunk_of_decision.append(str(msg.get("chunk_id", "")))
                elif msg.get("type") == "moderation_event":
                    payload = msg.get("payload", {})
                    if payload.get("latencyMs") is not None:
                        pipeline_by_chunk[str(payload.get("chunkId", ""))] = float(payload["latencyMs"])
                    if str(payload.get("transcript") or "").strip():
                        shown["moderation_events_with_text"] += 1
                elif msg.get("type") == "transcript":  # live transcript (D22)
                    if msg.get("payload", {}).get("partial"):
                        continue  # D23: the whole-utterance line replaces it
                    shown["transcript_messages"] += 1
                    if str(msg.get("payload", {}).get("text") or "").strip():
                        shown["transcripts_with_text"] += 1

        receiver = asyncio.create_task(receive())
        t0 = time.monotonic()
        for seq, pcm in enumerate(frames):
            # A slot is complete (and enters the shell's buffer) at its end.
            await asyncio.sleep(max(0.0, t0 + (seq + 1) * SLOT_SECONDS - time.monotonic()))
            await ws.send(struct.pack("<I", seq) + pcm)
            sent_at[seq] = time.monotonic()
        await asyncio.sleep(drain_s)
        receiver.cancel()

    async with httpx.AsyncClient(base_url=base, timeout=30) as http:
        counters = (await http.get("/health")).json().get("counters", {})
    for decision, chunk_id in zip(decisions, chunk_of_decision):
        if not decision.partial:
            decision.pipeline_ms = pipeline_by_chunk.get(chunk_id)
    return sent_at, decisions, transcript_coverage(shown, counters)


def transcript_coverage(shown: dict, counters: dict) -> dict:
    """Shown transcripts ÷ utterances closed by the segmenter (D22), plus the ASR counters."""
    utterances = counters.get("utterances") or 0

    def share(n: int) -> Optional[float]:
        return round(n / utterances, 4) if utterances else None

    speech = counters.get("speech_chunks") or 0
    asr = counters.get("asr_invocations") or 0
    return shown | {
        "utterances": utterances,
        "coverage": share(shown["transcripts_with_text"]),
        "coverage_flagged_only": share(shown["moderation_events_with_text"]),
        "compute_savings": round(1 - asr / speech, 4) if speech else None,
        "counters": counters,
    }


def _hardware() -> str:
    try:
        model = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    except (OSError, StopIteration):
        import platform  # noqa: PLC0415

        model = platform.processor() or platform.machine()
    return f"{model}, {os.cpu_count()} CPUs"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", type=Path, help="Audio clip to stream (any sample rate; mixed to mono).")
    src.add_argument("--synthetic", type=float, metavar="SECONDS",
                     help="Stream 1 s quiet + SECONDS loud noise (hardware smoke test).")
    parser.add_argument("--buffers", type=float, nargs="+", default=list(DEFAULT_BUFFERS),
                        help="Buffer lengths to evaluate, seconds.")
    parser.add_argument("--drain", type=float, default=10.0,
                        help="Seconds to keep listening after the last frame.")
    parser.add_argument("--ready-timeout", type=float, default=300.0,
                        help="Seconds to wait for the models to load.")
    parser.add_argument("--output", type=Path, help="Also write the report as JSON.")
    args = parser.parse_args(argv)

    audio = load_wav(args.wav) if args.wav else synthetic_clip(args.synthetic)
    frames = to_frames(audio)
    if not frames:
        parser.error("clip is shorter than one 250 ms frame")

    _prepare_env()
    port = _free_port()
    server, thread = _start_server(port)
    try:
        sent_at, decisions, coverage = asyncio.run(_stream(port, frames, args.drain, args.ready_timeout))
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    report = analyze(decisions, sent_at, args.buffers)
    hardware = _hardware()
    print(format_report(report, hardware))
    print(
        f"Transcripts shown: {coverage['transcripts_with_text']} / {coverage['utterances']} utterances "
        f"(coverage {coverage['coverage']}; flagged only {coverage['coverage_flagged_only']}); "
        f"compute savings {coverage['compute_savings']}"
    )
    if args.output:
        payload = asdict(report) | {
            "hardware": hardware,
            "clip_seconds": round(len(frames) * SLOT_SECONDS, 2),
            "source": str(args.wav) if args.wav else f"synthetic:{args.synthetic}",
            "transcripts": coverage,
        }
        args.output.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
