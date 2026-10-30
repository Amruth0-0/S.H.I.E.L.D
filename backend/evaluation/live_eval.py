"""
live_eval.py
────────────
Evaluate the moderation pipeline on the team's labelled live test set
(issue #27; kit in ``shield_models/live_eval/``, recordings in the gitignored
``datasets/raw/live_eval/``).

Each clip is replayed exactly like ``POST /sessions/{id}/analyze`` and the live
WebSocket worker: 250 ms frames → ``AudioChunker`` (500 ms / 250 ms overlap) →
VAD → ``run_inference_job`` (SER → ASR segmenter → ASR → toxicity → decision),
one fresh session per clip. Two extra calls per clip, outside the moderation
path, isolate the text stages from the SER gate: the toxicity model on the
ground-truth transcript, and Whisper on the whole clip (then toxicity on that).

Metrics (written to ``summary.json`` / ``summary.md``)
──────────────────────────────────────────────────────
- **SER, clip level**: the per-class probabilities of every VAD speech chunk
  are averaged and the argmax is the clip's emotion (``none`` when no chunk
  passed VAD). Accuracy, per-class precision/recall, confusion matrix.
- **Toxicity** precision/recall/F1, toxic = label ``toxic`` or ``offensive``:
  ``ground_truth_text`` (model on the annotated transcript),
  ``asr_text`` (model on the whole-clip Whisper transcript) and
  ``pipeline`` (any decision of the gated live path had a toxic/offensive label).
- **WER** of the whole-clip Whisper transcript (corpus WER = edits ÷ reference
  words, after lower-casing and stripping punctuation), and of the gated
  pipeline's transcripts joined per clip (``pipeline``: words never
  transcribed, e.g. dropped by the VAD, count as deletions).
- **Expected-action accuracy**: the clip's action is its most severe decision
  (mute > mask > flag_for_review > warn > allow; allow when nothing triggered),
  compared with :data:`EXPECTED_ACTIONS`. ``calm_toxic`` expects ``allow``: the
  SER gate is meant to skip calm speech, so calm insults are a known
  limitation, reported separately as ``calm_toxic_caught``.
- **Trigger rate** (triggered ÷ speech chunks, and share of clips with any
  trigger), **compute savings** = 1 − ASR calls ÷ speech chunks, also without
  the calm-speech fallback calls (``PIPELINE_ASR_FALLBACK``, D16).
- **Transcript coverage** (D22): share of utterances (ASR windows the
  segmenter closed) whose non-empty transcript reaches the UI as a live
  ``transcript`` message, and the same share for the pre-D22 rule that showed
  only emitted ``moderation_event`` messages (``flagged_only``: no clean fallback
  transcripts), with the pipeline WER of each.
- **Latency** p50/p95 per stage (SER per speech chunk; ASR, toxicity and
  pipeline total per decision), model time only — delivery latency through the
  WebSocket and delay buffer is ``decision_latency.py``'s job.
- The same metrics broken down per speaker, mic, noise and category, plus the
  hardware, the loaded models (with file hashes) and the pipeline thresholds.

Usage (from ``backend/``, models fetched with ``git lfs pull``)::

    PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --validate-only
    PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval [--data DIR] [--out DIR] [--gain-db -12]
    PYTHONPATH=..:. venv/bin/python -m evaluation.live_eval --concat-for-latency DIR \\
        [--categories angry_clean angry_toxic]

``PIPELINE_MODE`` defaults to ``real`` here; ``PIPELINE_MODE=mock`` runs the
whole flow without weights (numbers are then meaningless). ``--gain-db``
scales every clip before replay (−12 simulates a weak microphone, D21); the
whole-clip Whisper check gets the same level normalization as the pipeline
(``PIPELINE_INPUT_NORMALIZE``, off by default).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "datasets" / "raw" / "live_eval"
EXPORTED_DIR = REPO_ROOT / "shield_models" / "exported"

SAMPLE_RATE = 16_000
ANNOTATION_FIELDS = ("file", "speaker", "transcript", "emotion", "toxic", "mic", "noise")
EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised")
# Clips from corpora without emotion labels (e.g. MuTox): excluded from SER metrics.
UNKNOWN_EMOTION = "unknown"
CATEGORIES = (
    "calm_clean", "angry_clean", "angry_toxic", "calm_toxic", "fearful", "sad", "happy",
    "disgust",                         # acted corpora (CREMA-D)
    "natural_clean", "natural_toxic",  # natural speech without emotion labels (MuTox)
)
FILENAME_RE = re.compile(
    r"^(?P<speaker>[a-z0-9]+)_(?P<mic>[a-z0-9]+)_(?P<noise>[a-z0-9]+)_"
    r"(?P<category>" + "|".join(CATEGORIES) + r")_(?P<index>\d{2,})\.wav$"
)

# Labels record.sh writes per category (emotion, toxic).
CATEGORY_LABELS = {
    "calm_clean": ("neutral", 0),
    "angry_clean": ("angry", 0),
    "angry_toxic": ("angry", 1),
    "calm_toxic": ("neutral", 1),
    "fearful": ("fearful", 0),
    "sad": ("sad", 0),
    "happy": ("happy", 0),
    "disgust": ("disgust", 0),
    "natural_clean": (UNKNOWN_EMOTION, 0),
    "natural_toxic": (UNKNOWN_EMOTION, 1),
}

# Actions the system is designed to take per category.
EXPECTED_ACTIONS = {
    "calm_clean": ("allow",),
    "angry_clean": ("warn",),
    "angry_toxic": ("mask", "mute"),
    "calm_toxic": ("allow",),  # by design: the SER gate skips calm speech (known limitation)
    "fearful": ("allow", "warn"),
    "sad": ("allow", "warn"),
    "happy": ("allow", "warn"),
    "disgust": ("allow", "warn"),
    "natural_clean": ("allow", "warn"),
    # Real insults should be intercepted whatever the tone; calm ones that the
    # SER gate skips count as misses here (unlike the scripted calm_toxic set).
    "natural_toxic": ("mask", "mute"),
}
KNOWN_LIMITATION_CATEGORIES = ("calm_toxic",)

ACTION_RANK = {"allow": 0, "warn": 1, "flag_for_review": 2, "mask": 3, "mute": 4}
TOXIC_LABELS = {"toxic", "offensive", "harassment", "hate_speech", "threat"}
NO_SPEECH = "none"

# Mock services and older models use other spellings of the same classes.
_EMOTION_ALIASES = {"fear": "fearful", "surprise": "surprised", "disgusted": "disgust", "calm": "neutral"}


def normalise_emotion(label: str) -> str:
    label = label.strip().lower()
    return _EMOTION_ALIASES.get(label, label)


# ── Annotation validation ──────────────────────────────────────────────────────

@dataclass
class Annotation:
    file: str
    speaker: str
    transcript: str
    emotion: str
    toxic: int
    mic: str
    noise: str
    category: str

    @property
    def expected_actions(self) -> tuple[str, ...]:
        return EXPECTED_ACTIONS[self.category]


@dataclass
class Issue:
    severity: str  # "error" (clip excluded) | "warning" (clip kept)
    file: str
    message: str


def validate_dataset(data_dir: Path) -> tuple[list[Annotation], list[Issue]]:
    """Check ``annotations.csv`` against ``clips/``.

    Returns the usable annotations (rows without errors, in file-name order)
    and every problem found. Errors exclude a clip: missing or unreadable WAV,
    unknown labels, a file name that does not follow
    ``<speaker>_<mic>_<noise>_<category>_<NN>.wav``, metadata that contradicts
    the file name, an empty transcript or a duplicate row. Warnings keep it:
    labels that differ from the category's defaults (a hand correction),
    non-16 kHz-mono audio (resampled on load) and clips without a row.
    """
    issues: list[Issue] = []
    csv_path = data_dir / "annotations.csv"
    clips_dir = data_dir / "clips"
    if not csv_path.is_file():
        return [], [Issue("error", "annotations.csv", f"not found in {data_dir}")]

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
        if header != ANNOTATION_FIELDS:
            return [], [Issue(
                "error", "annotations.csv",
                f"header is {','.join(header)}; expected {','.join(ANNOTATION_FIELDS)}",
            )]
        rows = list(reader)

    seen: set[str] = set()
    valid: list[Annotation] = []
    for row in rows:
        name = (row.get("file") or "").strip()
        errors: list[str] = []
        if name in seen:
            issues.append(Issue("error", name, "duplicate row (later row ignored)"))
            continue
        seen.add(name)

        match = FILENAME_RE.match(name)
        if not match:
            errors.append("file name is not <speaker>_<mic>_<noise>_<category>_<NN>.wav")
        emotion = normalise_emotion(row.get("emotion") or "")
        if emotion not in EMOTIONS and emotion != UNKNOWN_EMOTION:
            errors.append(f"emotion '{row.get('emotion')}' not in {'/'.join(EMOTIONS)}/{UNKNOWN_EMOTION}")
        toxic_raw = (row.get("toxic") or "").strip()
        if toxic_raw not in ("0", "1"):
            errors.append(f"toxic '{toxic_raw}' is not 0 or 1")
        transcript = (row.get("transcript") or "").strip()
        if not transcript:
            errors.append("empty transcript")
        if match:
            for key in ("speaker", "mic", "noise"):
                if (row.get(key) or "").strip() != match[key]:
                    errors.append(f"{key} '{row.get(key)}' does not match the file name ('{match[key]}')")

        path = clips_dir / name
        if name and not path.is_file():
            errors.append("clip not found in clips/")
        elif name:
            errors.extend(_check_audio(path, issues))

        if errors:
            issues.extend(Issue("error", name or "<blank>", e) for e in errors)
            continue

        ann = Annotation(
            file=name, speaker=match["speaker"], transcript=transcript, emotion=emotion,
            toxic=int(toxic_raw), mic=match["mic"], noise=match["noise"], category=match["category"],
        )
        if (ann.emotion, ann.toxic) != CATEGORY_LABELS[ann.category]:
            default_emotion, default_toxic = CATEGORY_LABELS[ann.category]
            issues.append(Issue(
                "warning", name,
                f"labels {ann.emotion}/{ann.toxic} differ from {ann.category} defaults "
                f"{default_emotion}/{default_toxic} (kept as annotated)",
            ))
        valid.append(ann)

    if clips_dir.is_dir():
        for wav in sorted(clips_dir.glob("*.wav")):
            if wav.name not in seen:
                issues.append(Issue("warning", wav.name, "clip has no annotations.csv row (skipped)"))

    valid.sort(key=lambda a: a.file)
    return valid, issues


def _check_audio(path: Path, issues: list[Issue]) -> list[str]:
    """Return errors for unusable audio; append format warnings to ``issues``."""
    import soundfile as sf  # noqa: PLC0415

    try:
        info = sf.info(str(path))
    except Exception as exc:  # noqa: BLE001 — any decode failure makes the clip unusable
        return [f"unreadable audio: {exc}"]
    if info.duration < 0.5:
        return [f"only {info.duration:.2f} s of audio (one 500 ms chunk is the minimum)"]
    if info.samplerate != SAMPLE_RATE or info.channels != 1:
        issues.append(Issue(
            "warning", path.name,
            f"{info.samplerate} Hz, {info.channels} ch (resampled to 16 kHz mono on load)",
        ))
    return []


# ── Metric maths (pure) ────────────────────────────────────────────────────────

def normalise_text(text: str) -> list[str]:
    """Lower-case, drop punctuation except in-word apostrophes, split on whitespace."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def word_edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Levenshtein distance over words (substitutions + deletions + insertions)."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, start=1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp_word in enumerate(hypothesis, start=1):
            current[j] = min(
                previous[j] + 1,                               # deletion
                current[j - 1] + 1,                            # insertion
                previous[j - 1] + (ref_word != hyp_word),      # substitution / match
            )
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate of one utterance (1.0 for an empty hypothesis)."""
    ref = normalise_text(reference)
    if not ref:
        return 0.0 if not normalise_text(hypothesis) else 1.0
    return word_edit_distance(ref, normalise_text(hypothesis)) / len(ref)


def corpus_wer(pairs: Iterable[tuple[str, str]]) -> Optional[float]:
    """Total word edits ÷ total reference words over (reference, hypothesis) pairs."""
    edits = words = 0
    for reference, hypothesis in pairs:
        ref = normalise_text(reference)
        edits += word_edit_distance(ref, normalise_text(hypothesis))
        words += len(ref)
    return edits / words if words else None


def _ratio(num: float, den: float) -> Optional[float]:
    return round(num / den, 4) if den else None


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Precision/recall/F1/accuracy for the positive class (None when undefined)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and precision + recall > 0
        else (0.0 if precision is not None and recall is not None else None)
    )
    return {
        "n": len(y_true), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": _ratio(tp + tn, len(y_true)),
    }


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    """Confusion matrix ``matrix[true][pred]`` plus accuracy and per-class P/R.

    Predicted labels outside ``labels`` (e.g. ``none``) get their own column.
    """
    columns = list(labels) + sorted({p for p in y_pred if p not in labels})
    matrix = {t: {p: 0 for p in columns} for t in labels}
    for t, p in zip(y_true, y_pred):
        matrix.setdefault(t, {c: 0 for c in columns})[p] += 1
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        predicted = sum(matrix[t][label] for t in matrix)
        support = sum(matrix[label].values())
        per_class[label] = {
            "support": support, "precision": _ratio(tp, predicted), "recall": _ratio(tp, support),
        }
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return {
        "labels": list(labels), "columns": columns, "matrix": matrix,
        "accuracy": _ratio(correct, len(y_true)), "per_class": per_class,
    }


# Labels of the binary SER gate (decisions.md D24) and the emotions it calls aggressive.
BINARY_SER_LABELS = ("aggressive", "non_aggressive")
AGGRESSIVE_EMOTIONS = ("angry", "fearful", "disgust")


def ser_confusion(records: Sequence[dict]) -> dict:
    """SER confusion matrix of labelled clips.

    A binary head (D24) predicts ``aggressive`` / ``non_aggressive``; its clips
    are scored against the annotation mapped the same way (angry, fearful,
    disgust → aggressive), so the accuracy measures the gate's own decision.
    """
    y_true = [r["emotion_true"] for r in records]
    y_pred = [r["emotion_pred"] for r in records]
    if any(p in BINARY_SER_LABELS for p in y_pred):
        y_true = ["aggressive" if t in AGGRESSIVE_EMOTIONS else "non_aggressive" for t in y_true]
        return confusion_matrix(y_true, y_pred, BINARY_SER_LABELS)
    return confusion_matrix(y_true, y_pred, EMOTIONS)


def aggregate_emotion(chunk_scores: Sequence[dict]) -> tuple[str, dict]:
    """Clip emotion = argmax of the mean per-class probability over speech chunks."""
    if not chunk_scores:
        return NO_SPEECH, {}
    totals: dict[str, float] = defaultdict(float)
    for scores in chunk_scores:
        for label, prob in scores.items():
            totals[normalise_emotion(label)] += float(prob)
    mean = {label: round(total / len(chunk_scores), 4) for label, total in totals.items()}
    return max(mean, key=mean.get), mean


def most_severe(actions: Iterable[str]) -> str:
    return max(actions, key=lambda a: ACTION_RANK.get(a, 0), default="allow")


def percentiles(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "mean": round(float(arr.mean()), 1),
        "max": round(float(arr.max()), 1),
    }


# ── Per-clip run ───────────────────────────────────────────────────────────────

@dataclass
class ChunkResult:
    index: int
    start_ms: float
    speech: bool
    emotion: Optional[str] = None
    confidence: Optional[float] = None
    triggered: bool = False
    ser_ms: Optional[float] = None
    scores: Optional[dict] = None
    asr_debounced: bool = False
    action: Optional[str] = None
    transcript: Optional[str] = None
    toxicity_label: Optional[str] = None
    toxicity_confidence: Optional[float] = None
    asr_ms: Optional[float] = None
    toxicity_ms: Optional[float] = None
    total_ms: Optional[float] = None
    partial_action: Optional[str] = None
    """Action of a partial transcript ending at this chunk (D23); its text is not kept."""
    partial_toxicity_label: Optional[str] = None


@dataclass
class ClipRun:
    """What the live path did with one clip."""

    chunks: list[ChunkResult] = field(default_factory=list)
    asr_calls: int = 0
    asr_fallback_calls: int = 0
    """Of ``asr_calls``: untriggered utterances (calm-speech fallback, D16)."""
    asr_debounced: int = 0
    asr_partial_calls: int = 0
    """Of ``asr_calls``: partial transcripts of open utterances (D23)."""
    partial_decisions: int = 0
    """Partials that were masked or muted, i.e. sent to the shell early (D23)."""
    wall_ms: float = 0.0
    utterances: int = 0
    """ASR windows closed by the segmenter, admitted or not (D22 coverage denominator)."""
    shown: list[str] = field(default_factory=list)
    """Non-empty transcripts sent as live ``transcript`` messages (D22)."""
    shown_flagged_only: list[str] = field(default_factory=list)
    """Of ``shown``: those also emitted as ``moderation_event`` (all the UI showed before D22)."""

    @property
    def speech_chunks(self) -> list[ChunkResult]:
        return [c for c in self.chunks if c.speech]

    @property
    def decisions(self) -> list[ChunkResult]:
        return [c for c in self.chunks if c.action is not None]

    @property
    def action(self) -> str:
        actions = [c.action for c in self.decisions] + [c.partial_action for c in self.chunks if c.partial_action]
        return most_severe(actions)

    @property
    def pipeline_toxic(self) -> int:
        labels = [c.toxicity_label for c in self.decisions] + [c.partial_toxicity_label for c in self.chunks]
        return int(any((label or "").lower() in TOXIC_LABELS for label in labels))

    @property
    def pipeline_transcript(self) -> str:
        return " ".join(c.transcript for c in self.decisions if c.transcript)


async def run_clip(pipeline, pcm: bytes, session_id: str, vad=None) -> ClipRun:
    """Replay ``pcm`` through the live path, as ``POST /sessions/{id}/analyze`` does.

    Mirrors the loop in ``controllers/sessions.py::analyze_audio`` minus persistence:
    250 ms frames with consecutive seqs → AudioChunker → VAD → run_inference_job,
    with the configured ASR segmenter (utterance windows by default) flushed
    on silence and at the end of the clip.
    """
    from services.audio_buffer import RollingAudioBuffer  # noqa: PLC0415
    from services.chunk_processor import AudioChunker  # noqa: PLC0415
    from config.settings import settings  # noqa: PLC0415
    from services.inference_worker import (  # noqa: PLC0415
        InferenceJob,
        admit_request,
        asr_context_seconds,
        build_segmenter,
        build_transcript_message,
        run_asr_request,
        run_inference_job,
        should_emit,
    )
    from services.vad import build_vad  # noqa: PLC0415

    vad = vad or build_vad()
    bps = settings.bytes_per_sample
    chunker = AudioChunker(session_id)
    asr_window_seconds = asr_context_seconds()
    buffer = RollingAudioBuffer(session_id, history_seconds=asr_window_seconds)
    segmenter = build_segmenter()
    asr_window_bytes = int(asr_window_seconds * settings.SAMPLE_RATE) * bps
    counters: dict[str, int] = defaultdict(int)

    def count(name: str) -> None:
        counters[name] += 1

    run = ClipRun()

    def apply(decision, request) -> None:
        # A window's decision belongs to the last speech chunk it covers.
        result = run.chunks[request.job.chunk_index]
        if request.partial:  # D23: only what reaches the shell; the final line carries the text
            result.partial_action = decision.action
            result.partial_toxicity_label = decision.toxicity_label
            run.partial_decisions += decision.action in ("mask", "mute")
            return
        result.action = decision.action
        result.transcript = decision.transcript
        result.toxicity_label = decision.toxicity_label
        result.toxicity_confidence = decision.toxicity_confidence
        result.asr_ms = decision.asr_latency_ms
        result.toxicity_ms = decision.toxicity_latency_ms
        result.total_ms = decision.total_latency_ms
        if decision.transcript.strip() and build_transcript_message(decision, request) is not None:
            run.shown.append(decision.transcript)
            if should_emit(decision, request):
                run.shown_flagged_only.append(decision.transcript)

    async def run_request(request) -> None:
        request = admit_request(request, pipeline, count)
        if request is not None:
            apply(await run_asr_request(pipeline, session_id, request, settings.SAMPLE_RATE, count), request)

    started = time.perf_counter()
    step = settings.step_bytes
    for seq, offset in enumerate(range(0, len(pcm), step)):
        chunker.ingest(seq, pcm[offset:offset + step], buffer)
        for chunk in chunker.process_buffer(buffer):
            is_speech, _ = vad.is_speech_chunk(chunk["pcm_data"])
            result = ChunkResult(index=len(run.chunks), start_ms=chunk["start_ms"], speech=is_speech)
            run.chunks.append(result)
            end_byte = (chunk["start_sample"] + chunk["sample_count"]) * bps
            if not is_speech:
                await run_request(segmenter.on_silence(end_byte))
                continue
            window, window_start = buffer.recent_audio(end_byte, asr_window_bytes)
            job = InferenceJob(
                chunk_id=chunk["chunk_id"],
                chunk_index=result.index,
                pcm=chunk["pcm_data"],
                start_ms=chunk["start_ms"],
                end_ms=chunk["end_ms"],
                end_byte=end_byte,
                window=window,
                window_start_byte=window_start,
                enqueued_at=time.monotonic(),
                start_chunk_idx=chunk["start_chunk_idx"],
                end_chunk_idx=chunk["end_chunk_idx"],
            )
            debounced_before = counters["asr_debounced"]
            ser, decision, request = await run_inference_job(
                pipeline, session_id, job, segmenter, settings.SAMPLE_RATE, count=count
            )
            result.emotion = normalise_emotion(ser.emotion)
            result.confidence = round(ser.confidence, 4)
            result.triggered = ser.triggered
            result.ser_ms = ser.latency_ms
            result.scores = ser.raw_scores or {ser.emotion: ser.confidence}
            result.asr_debounced = counters["asr_debounced"] > debounced_before
            if decision is not None and request is not None:
                apply(decision, request)
    # The clip ended mid-utterance: transcribe what is left.
    await run_request(segmenter.flush())
    run.asr_calls = counters["asr_invocations"]
    run.asr_fallback_calls = counters["asr_fallback_invocations"]
    run.asr_debounced = counters["asr_debounced"]
    run.utterances = counters["utterances"]
    run.asr_partial_calls = counters["asr_partial_invocations"]
    run.wall_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return run


def p_toxic(label: str, confidence: float) -> float:
    """P(toxic) from a (label, confidence) pair, as the decision engine reads it."""
    return round(confidence if label.lower() in TOXIC_LABELS else 1.0 - confidence, 4)


def apply_gain(audio: np.ndarray, gain_db: float) -> np.ndarray:
    """``audio`` scaled by ``gain_db`` (0 = unchanged)."""
    return audio if not gain_db else audio * np.float32(10.0 ** (gain_db / 20.0))


async def evaluate_clip(pipeline, ann: Annotation, audio: np.ndarray, vad=None, gain_db: float = 0.0) -> dict:
    """Run one clip through the live path and the two isolated text checks."""
    from services.inference_worker import asr_input_audio  # noqa: PLC0415

    pcm = (np.clip(apply_gain(audio, gain_db), -1.0, 1.0) * 32767).astype("<i2").tobytes()
    session_id = f"live_eval_{uuid.uuid4().hex[:8]}"
    run = await run_clip(pipeline, pcm, session_id, vad=vad)

    gt_tox = await pipeline.process_text(ann.transcript, session_id)
    full_asr = await pipeline.transcribe(asr_input_audio(pcm), SAMPLE_RATE)
    asr_text = full_asr.transcript if not full_asr.fallback else ""
    asr_tox = await pipeline.process_text(asr_text, session_id) if asr_text else None

    emotion_pred, mean_scores = aggregate_emotion([c.scores for c in run.speech_chunks if c.scores])
    action = run.action
    speech = len(run.speech_chunks)
    return {
        "file": ann.file,
        "speaker": ann.speaker,
        "mic": ann.mic,
        "noise": ann.noise,
        "category": ann.category,
        "emotion_true": ann.emotion,
        "emotion_pred": emotion_pred,
        "ser_correct": "" if ann.emotion == UNKNOWN_EMOTION else int(emotion_pred == ann.emotion),
        "toxic_true": ann.toxic,
        "toxic_pred_gt_text": int(gt_tox.toxicity_label.lower() in TOXIC_LABELS),
        "p_toxic_gt_text": p_toxic(gt_tox.toxicity_label, gt_tox.toxicity_confidence),
        "toxic_pred_asr_text": int(asr_tox is not None and asr_tox.toxicity_label.lower() in TOXIC_LABELS),
        "p_toxic_asr_text": p_toxic(asr_tox.toxicity_label, asr_tox.toxicity_confidence) if asr_tox else 0.0,
        "toxic_pred_pipeline": run.pipeline_toxic,
        "action": action,
        "expected_actions": "|".join(ann.expected_actions),
        "action_correct": int(action in ann.expected_actions),
        "chunks": len(run.chunks),
        "speech_chunks": speech,
        "triggered_chunks": sum(1 for c in run.speech_chunks if c.triggered),
        "asr_calls": run.asr_calls,
        "asr_fallback_calls": run.asr_fallback_calls,
        "asr_partial_calls": run.asr_partial_calls,
        "partial_decisions": run.partial_decisions,
        "asr_debounced": run.asr_debounced,
        "any_trigger": int(any(c.triggered for c in run.speech_chunks)),
        "transcript_gt": ann.transcript,
        "transcript_asr": asr_text,
        "asr_failed": int(full_asr.fallback),
        "wer": round(wer(ann.transcript, asr_text), 4),
        "transcript_pipeline": run.pipeline_transcript,
        "wer_pipeline": round(wer(ann.transcript, run.pipeline_transcript), 4),
        "utterances": run.utterances,
        "transcripts_shown": len(run.shown),
        "transcripts_shown_flagged_only": len(run.shown_flagged_only),
        "transcript_shown": " ".join(run.shown),
        "transcript_shown_flagged_only": " ".join(run.shown_flagged_only),
        "audio_s": round(len(audio) / SAMPLE_RATE, 2),
        "wall_ms": run.wall_ms,
        "full_asr_ms": round(full_asr.latency_ms, 1),
        "mean_scores": mean_scores,
        "chunk_results": [asdict(c) for c in run.chunks],
    }


# ── Summary ────────────────────────────────────────────────────────────────────

def summarise(records: Sequence[dict]) -> dict:
    """Aggregate per-clip records into the report's metric block."""
    if not records:
        return {"clips": 0}
    speech = sum(r["speech_chunks"] for r in records)
    asr_calls = sum(r["asr_calls"] for r in records)
    fallback_calls = sum(r.get("asr_fallback_calls", 0) for r in records)
    triggered = sum(r["triggered_chunks"] for r in records)
    y_tox = [r["toxic_true"] for r in records]
    scored = [r for r in records if r["category"] not in KNOWN_LIMITATION_CATEGORIES]
    limitation = [r for r in records if r["category"] in KNOWN_LIMITATION_CATEGORIES]
    by_category = {
        cat: _ratio(sum(r["action_correct"] for r in rs), len(rs))
        for cat in CATEGORIES
        if (rs := [r for r in records if r["category"] == cat])
    }
    return {
        "clips": len(records),
        "audio_seconds": round(sum(r["audio_s"] for r in records), 1),
        # Clips without an emotion label (natural speech) do not count for SER.
        "ser": ser_confusion([r for r in records if r["emotion_true"] != UNKNOWN_EMOTION]),
        "toxicity": {
            "ground_truth_text": binary_metrics(y_tox, [r["toxic_pred_gt_text"] for r in records]),
            "asr_text": binary_metrics(y_tox, [r["toxic_pred_asr_text"] for r in records]),
            "pipeline": binary_metrics(y_tox, [r["toxic_pred_pipeline"] for r in records]),
        },
        "wer": {
            "corpus": _round(corpus_wer((r["transcript_gt"], r["transcript_asr"]) for r in records)),
            "mean_per_clip": round(float(np.mean([r["wer"] for r in records])), 4),
            "pipeline": _round(corpus_wer((r["transcript_gt"], r.get("transcript_pipeline", "")) for r in records)),
            "asr_failures": sum(r["asr_failed"] for r in records),
        },
        "actions": {
            "accuracy": _ratio(sum(r["action_correct"] for r in records), len(records)),
            "accuracy_excluding_known_limitations": _ratio(
                sum(r["action_correct"] for r in scored), len(scored)
            ),
            "by_category": by_category,
            "counts": _action_counts(records),
            "calm_toxic_caught": _ratio(
                sum(1 for r in limitation if r["action"] != "allow"), len(limitation)
            ),
        },
        "trigger_rate": {
            "per_speech_chunk": _ratio(triggered, speech),
            "per_clip": _ratio(sum(r["any_trigger"] for r in records), len(records)),
        },
        "compute": {
            "chunks": sum(r["chunks"] for r in records),
            "speech_chunks": speech,
            "clips_with_speech": sum(1 for r in records if r["speech_chunks"]),
            "triggered_chunks": triggered,
            "asr_calls": asr_calls,
            "asr_debounced": sum(r["asr_debounced"] for r in records),
            "savings": _ratio(speech - asr_calls, speech),
            # Calm-speech fallback (D16): its calls, and savings of the SER gate alone.
            "asr_fallback_calls": fallback_calls,
            "savings_without_fallback": _ratio(speech - (asr_calls - fallback_calls), speech),
            # Streaming partials (D23): their calls (part of asr_calls) and early mask/mute decisions.
            "asr_partial_calls": sum(r.get("asr_partial_calls", 0) for r in records),
            "partial_decisions": sum(r.get("partial_decisions", 0) for r in records),
        },
        "transcripts": _coverage(records),
        "latency_ms": _latency(records),
    }


def _coverage(records: Sequence[dict]) -> dict:
    """Transcript coverage (D22): shown transcripts ÷ utterances, now and under the pre-D22 rule."""
    utterances = sum(r.get("utterances", 0) for r in records)
    shown = sum(r.get("transcripts_shown", 0) for r in records)
    flagged = sum(r.get("transcripts_shown_flagged_only", 0) for r in records)
    return {
        "utterances": utterances,
        "shown": shown,
        "coverage": _ratio(shown, utterances),
        "wer_shown": _round(corpus_wer((r["transcript_gt"], r.get("transcript_shown", "")) for r in records)),
        "shown_flagged_only": flagged,
        "coverage_flagged_only": _ratio(flagged, utterances),
        "wer_shown_flagged_only": _round(corpus_wer(
            (r["transcript_gt"], r.get("transcript_shown_flagged_only", "")) for r in records
        )),
        "clips_with_a_shown_transcript": sum(1 for r in records if r.get("transcripts_shown", 0)),
        "clips_with_a_shown_transcript_flagged_only": sum(
            1 for r in records if r.get("transcripts_shown_flagged_only", 0)
        ),
    }


def _round(value: Optional[float]) -> Optional[float]:
    return round(value, 4) if value is not None else None


def _action_counts(records: Sequence[dict]) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for r in records:
        row = counts.setdefault(r["category"], {a: 0 for a in ACTION_RANK})
        row[r["action"]] = row.get(r["action"], 0) + 1
    return counts


def _latency(records: Sequence[dict]) -> dict:
    chunks = [c for r in records for c in r["chunk_results"] if c["speech"]]
    decided = [c for c in chunks if c["action"] is not None]
    return {
        "ser": percentiles([c["ser_ms"] for c in chunks if c["ser_ms"] is not None]),
        "asr": percentiles([c["asr_ms"] for c in decided if c["asr_ms"]]),
        "toxicity": percentiles([c["toxicity_ms"] for c in decided if c["toxicity_ms"]]),
        "pipeline_total": percentiles([c["total_ms"] for c in decided]),
        "full_clip_asr": percentiles([r["full_asr_ms"] for r in records]),
        "real_time_factor": _round(
            sum(r["wall_ms"] for r in records) / 1000.0 / sum(r["audio_s"] for r in records)
            if sum(r["audio_s"] for r in records) else None
        ),
    }


def breakdowns(records: Sequence[dict], keys: Sequence[str] = ("speaker", "mic", "noise", "category")) -> dict:
    """Headline metrics per value of each grouping key."""
    out: dict[str, dict] = {}
    for key in keys:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            groups[r[key]].append(r)
        out[key] = {}
        for value, rs in sorted(groups.items()):
            s = summarise(rs)
            out[key][value] = {
                "clips": s["clips"],
                "ser_accuracy": s["ser"]["accuracy"],
                "action_accuracy": s["actions"]["accuracy"],
                "toxicity_f1_pipeline": s["toxicity"]["pipeline"]["f1"],
                "toxicity_f1_asr_text": s["toxicity"]["asr_text"]["f1"],
                "wer": s["wer"]["corpus"],
                "trigger_rate_per_clip": s["trigger_rate"]["per_clip"],
                "compute_savings": s["compute"]["savings"],
            }
    return out


# ── Report writing ─────────────────────────────────────────────────────────────

CSV_FIELDS = (
    "file", "speaker", "mic", "noise", "category", "emotion_true", "emotion_pred", "ser_correct",
    "toxic_true", "toxic_pred_gt_text", "p_toxic_gt_text", "toxic_pred_asr_text", "p_toxic_asr_text",
    "toxic_pred_pipeline", "action", "expected_actions", "action_correct", "chunks", "speech_chunks",
    "triggered_chunks", "asr_calls", "asr_fallback_calls", "asr_partial_calls", "partial_decisions", "asr_debounced", "any_trigger", "wer", "asr_failed",
    "transcript_gt", "transcript_asr", "transcript_pipeline", "wer_pipeline", "audio_s", "wall_ms", "full_asr_ms",
    "utterances", "transcripts_shown", "transcripts_shown_flagged_only",
)


def write_reports(out_dir: Path, records: Sequence[dict], report: dict) -> dict[str, Path]:
    """Write per_clip.csv, per_clip.json, summary.json and summary.md into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "per_clip_csv": out_dir / "per_clip.csv",
        "per_clip_json": out_dir / "per_clip.json",
        "summary_json": out_dir / "summary.json",
        "summary_md": out_dir / "summary.md",
    }
    with paths["per_clip_csv"].open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    paths["per_clip_json"].write_text(json.dumps(list(records), indent=2), encoding="utf-8")
    paths["summary_json"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths["summary_md"].write_text(format_summary(report), encoding="utf-8")
    return paths


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def format_summary(report: dict) -> str:
    m = report["metrics"]
    lines = [
        "# Live test set evaluation",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Data: `{report['data_dir']}` ({m.get('clips', 0)} clips, {m.get('audio_seconds', 0)} s)",
        f"- Pipeline mode: **{report['pipeline']['mode']}**",
        f"- Hardware: {report['hardware']}",
        f"- Commit: {report.get('git_commit') or 'unknown'}",
        f"- Validation: {report['validation']['errors']} error(s), {report['validation']['warnings']} warning(s)",
        f"- Input gain: {report.get('input_gain_db', 0.0):+g} dB | VAD: {report.get('vad_engine', 'unknown')} | "
        f"ASR input normalization: {report.get('input_normalize', 'unknown')}",
    ]
    if report["pipeline"]["mode"] != "real":
        lines += ["", "> **Mock pipeline: these numbers are not model results.**"]
    if not m.get("clips"):
        return "\n".join(lines + ["", "No usable clips."]) + "\n"

    ser, tox, act = m["ser"], m["toxicity"], m["actions"]
    lines += [
        "", "## Headline", "",
        "| Metric | Value |", "|---|---|",
        f"| SER clip accuracy (mean chunk probabilities → argmax) | {_fmt(ser['accuracy'])} |",
        f"| Toxicity F1, ground-truth text | {_fmt(tox['ground_truth_text']['f1'])} |",
        f"| Toxicity F1, whole-clip ASR text | {_fmt(tox['asr_text']['f1'])} |",
        f"| Toxicity F1, gated pipeline | {_fmt(tox['pipeline']['f1'])} |",
        f"| WER (corpus), whole clip / gated pipeline | {_fmt(m['wer']['corpus'])} / "
        f"{_fmt(m['wer'].get('pipeline'))} |",
        f"| Speech chunks (clips with any) | {m['compute']['speech_chunks']} "
        f"({m['compute'].get('clips_with_speech')} / {m['clips']}) |",
        f"| Expected-action accuracy | {_fmt(act['accuracy'])} |",
        f"| … excluding calm_toxic (known limitation) | {_fmt(act['accuracy_excluding_known_limitations'])} |",
        f"| calm_toxic clips acted on anyway | {_fmt(act['calm_toxic_caught'])} |",
        f"| Trigger rate per speech chunk / per clip | {_fmt(m['trigger_rate']['per_speech_chunk'])} / "
        f"{_fmt(m['trigger_rate']['per_clip'])} |",
        f"| Compute savings (1 − ASR calls ÷ speech chunks) | {_fmt(m['compute']['savings'])} "
        f"({m['compute']['asr_calls']} / {m['compute']['speech_chunks']}) |",
        f"| … SER-gated calls only (excluding {m['compute']['asr_fallback_calls']} calm-speech "
        f"fallback calls) | {_fmt(m['compute']['savings_without_fallback'])} |",
        f"| Partial-transcript calls / early mask-or-mute decisions (D23) | "
        f"{m['compute'].get('asr_partial_calls', 0)} / {m['compute'].get('partial_decisions', 0)} |",
    ]
    cov = m.get("transcripts")
    if cov:
        lines += [
            f"| Transcript coverage, live transcript / flagged only (pre-D22) | {_fmt(cov['coverage'])} "
            f"({cov['shown']} / {cov['utterances']}) / {_fmt(cov['coverage_flagged_only'])} "
            f"({cov['shown_flagged_only']} / {cov['utterances']}) |",
            f"| WER of the shown transcripts, live transcript / flagged only | {_fmt(cov['wer_shown'])} / "
            f"{_fmt(cov['wer_shown_flagged_only'])} |",
        ]
    lines += [
        "", "## Toxicity (toxic = label toxic or offensive)", "",
        "| Input | n | TP | FP | FN | TN | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, b in tox.items():
        lines.append(
            f"| {name} | {b['n']} | {b['tp']} | {b['fp']} | {b['fn']} | {b['tn']} | "
            f"{_fmt(b['precision'])} | {_fmt(b['recall'])} | {_fmt(b['f1'])} |"
        )

    cols = ser["columns"]
    lines += ["", "## SER confusion matrix (rows = annotated, columns = predicted)", "",
              "| true \\ pred | " + " | ".join(cols) + " | recall |",
              "|---" * (len(cols) + 2) + "|"]
    for label in ser["labels"]:
        row = ser["matrix"][label]
        if not sum(row.values()):
            continue
        lines.append(f"| {label} | " + " | ".join(str(row[c]) for c in cols)
                     + f" | {_fmt(ser['per_class'][label]['recall'])} |")

    lines += ["", "## Actions per category", "",
              "| Category | Expected | " + " | ".join(ACTION_RANK) + " | Accuracy |",
              "|---" * (len(ACTION_RANK) + 3) + "|"]
    for cat, counts in act["counts"].items():
        lines.append(f"| {cat} | {'/'.join(EXPECTED_ACTIONS[cat])} | "
                     + " | ".join(str(counts.get(a, 0)) for a in ACTION_RANK)
                     + f" | {_fmt(act['by_category'].get(cat))} |")

    lines += ["", "## Latency (ms, model time; no WebSocket/queueing)", "",
              "| Stage | n | p50 | p95 | max |", "|---|---|---|---|---|"]
    for stage, p in m["latency_ms"].items():
        if isinstance(p, dict) and p.get("n"):
            lines.append(f"| {stage} | {p['n']} | {p['p50']} | {p['p95']} | {p['max']} |")
    lines.append(f"\nReal-time factor (processing ÷ audio time): {_fmt(m['latency_ms']['real_time_factor'])}")

    for key, groups in report["breakdowns"].items():
        lines += ["", f"## By {key}", "",
                  f"| {key} | clips | SER acc | action acc | tox F1 (pipeline) | tox F1 (ASR) | WER | "
                  "trigger/clip | savings |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for value, g in groups.items():
            lines.append(
                f"| {value} | {g['clips']} | {_fmt(g['ser_accuracy'])} | {_fmt(g['action_accuracy'])} | "
                f"{_fmt(g['toxicity_f1_pipeline'])} | {_fmt(g['toxicity_f1_asr_text'])} | {_fmt(g['wer'])} | "
                f"{_fmt(g['trigger_rate_per_clip'])} | {_fmt(g['compute_savings'])} |"
            )

    lines += ["", "## Models", ""]
    for stage, status in report["pipeline"]["models"].items():
        lines.append(f"- {stage}: {status.get('implementation')} — {status.get('detail') or ''}")
    for f in report["model_files"]:
        lines.append(f"- `{f['file']}` {f['bytes']} B sha256 {f['sha256'][:16]}…")
    return "\n".join(lines) + "\n"


# ── Environment record ─────────────────────────────────────────────────────────

def model_files(runtime_description: dict) -> list[dict]:
    """Size and SHA-256 of the exported model files named in the runtime's details."""
    details = " ".join(str(m.get("detail") or "") for m in runtime_description.get("models", {}).values())
    files = []
    for path in sorted(EXPORTED_DIR.glob("*")):
        if path.is_file() and path.name in details:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
    return files


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ── Concatenation for decision_latency.py ──────────────────────────────────────

def concat_for_latency(
    annotations: Sequence[Annotation], data_dir: Path, out_dir: Path,
    categories: Sequence[str], gap_s: float = 0.0,
) -> tuple[Path, int]:
    """Join the clips of ``categories`` (file-name order) into one 16 kHz WAV."""
    import soundfile as sf  # noqa: PLC0415

    from evaluation.decision_latency import load_wav  # noqa: PLC0415

    chosen = [a for a in annotations if a.category in categories]
    if not chosen:
        raise ValueError(f"no valid clips in categories {', '.join(categories)}")
    gap = np.zeros(int(gap_s * SAMPLE_RATE), dtype=np.float32)
    parts: list[np.ndarray] = []
    for ann in chosen:
        if parts and len(gap):
            parts.append(gap)
        parts.append(load_wav(data_dir / "clips" / ann.file))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"concat_{'+'.join(sorted(categories))}.wav"
    sf.write(str(out), np.concatenate(parts), SAMPLE_RATE, subtype="PCM_16")
    return out, len(chosen)


# ── CLI ────────────────────────────────────────────────────────────────────────

def _print_issues(issues: Sequence[Issue]) -> None:
    for issue in issues:
        print(f"  {issue.severity.upper():7s} {issue.file}: {issue.message}")


async def evaluate(
    annotations: Sequence[Annotation], data_dir: Path, runtime, vad=None,
    progress: bool = True, gain_db: float = 0.0,
) -> list[dict]:
    from evaluation.decision_latency import load_wav  # noqa: PLC0415

    records = []
    for i, ann in enumerate(annotations, start=1):
        audio = load_wav(data_dir / "clips" / ann.file)
        # A shared ``vad`` is for tests; otherwise every clip gets a fresh one, like a session.
        record = await evaluate_clip(runtime.pipeline, ann, audio, vad=vad, gain_db=gain_db)
        records.append(record)
        if progress:
            print(f"  [{i}/{len(annotations)}] {ann.file}: {record['emotion_pred']} / {record['action']}"
                  f" ({'ok' if record['action_correct'] else 'expected ' + record['expected_actions']})")
    return records


def build_report(records, issues, runtime, data_dir: Path, hardware: str, gain_db: float = 0.0) -> dict:
    from config.settings import settings  # noqa: PLC0415
    from services.vad import vad_engine_name  # noqa: PLC0415

    description = runtime.describe()
    config = asdict(runtime.pipeline.config) if runtime.pipeline is not None else {}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "git_commit": git_commit(),
        "hardware": hardware,
        "pipeline": description,
        "pipeline_config": config,
        "input_gain_db": gain_db,
        "vad_engine": vad_engine_name(),
        "input_normalize": settings.PIPELINE_INPUT_NORMALIZE,
        "model_files": model_files(description),
        "validation": {
            "errors": sum(1 for i in issues if i.severity == "error"),
            "warnings": sum(1 for i in issues if i.severity == "warning"),
            "issues": [asdict(i) for i in issues],
        },
        "aggregation": (
            "Clip emotion = argmax of the mean SER probabilities over VAD speech chunks "
            "('none' without speech). Clip action = most severe decision "
            "(mute > mask > flag_for_review > warn > allow), allow when nothing triggered."
        ),
        "expected_actions": {k: list(v) for k, v in EXPECTED_ACTIONS.items()},
        "metrics": summarise(records),
        "breakdowns": breakdowns(records) if records else {},
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the pipeline on the labelled live test set.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR,
                        help="Folder with annotations.csv and clips/ (default: datasets/raw/live_eval).")
    parser.add_argument("--out", type=Path, help="Report folder (default: <data>/results).")
    parser.add_argument("--validate-only", action="store_true", help="Only check annotations against clips.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on any validation error.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N clips (smoke run).")
    parser.add_argument("--concat-for-latency", type=Path, metavar="DIR",
                        help="Write one WAV of --categories into DIR for decision_latency.py, then exit.")
    parser.add_argument("--categories", nargs="+", default=["angry_clean", "angry_toxic"], choices=CATEGORIES,
                        help="Categories joined by --concat-for-latency.")
    parser.add_argument("--gap", type=float, default=0.0, help="Seconds of silence between joined clips.")
    parser.add_argument("--gain-db", type=float, default=0.0,
                        help="Scale every clip by this many dB before replay (e.g. -12: a weak microphone).")
    args = parser.parse_args(argv)

    data_dir = args.data.resolve()
    annotations, issues = validate_dataset(data_dir)
    errors = [i for i in issues if i.severity == "error"]
    print(f"Validated {data_dir}: {len(annotations)} usable clip(s), "
          f"{len(errors)} error(s), {len(issues) - len(errors)} warning(s)")
    _print_issues(issues)
    if args.strict and errors:
        return 1
    if args.validate_only:
        return 1 if errors else 0
    if not annotations:
        print("Nothing to evaluate.")
        return 1

    if args.concat_for_latency:
        out, n = concat_for_latency(annotations, data_dir, args.concat_for_latency, args.categories, args.gap)
        print(f"Joined {n} clip(s) into {out}\nNext, from backend/:\n"
              f"  PYTHONPATH=..:. venv/bin/python -m evaluation.decision_latency --wav {out} "
              f"--output {out.with_suffix('.latency.json')}")
        return 0

    if args.limit:
        annotations = annotations[:args.limit]
    os.environ.setdefault("PIPELINE_MODE", "real")
    from evaluation.decision_latency import _hardware  # noqa: PLC0415
    from pipeline.factory import build_runtime_from_settings  # noqa: PLC0415

    print(f"Loading models (PIPELINE_MODE={os.environ['PIPELINE_MODE']})…")
    runtime = build_runtime_from_settings()
    if not runtime.ready:
        print(f"Pipeline not ready: {runtime.failure_summary()}\n"
              "Fetch the weights with `git lfs pull` (or set PIPELINE_MODE=mock for a dry run).")
        return 2
    try:
        records = asyncio.run(evaluate(annotations, data_dir, runtime, gain_db=args.gain_db))
    finally:
        if runtime.executor is not None:
            runtime.executor.shutdown(wait=False)

    report = build_report(records, issues, runtime, data_dir, _hardware(), gain_db=args.gain_db)
    paths = write_reports(args.out or data_dir / "results", records, report)
    print()
    print(paths["summary_md"].read_text(encoding="utf-8"))
    print("Wrote " + ", ".join(str(p) for p in paths.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
