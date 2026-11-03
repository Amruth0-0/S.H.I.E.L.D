"""Tests for evaluation/live_eval.py: validation, metric maths, aggregation and
report writing on tiny synthetic clips with the mock pipeline (no weights)."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from evaluation.live_eval import (
    apply_gain,
    ANNOTATION_FIELDS,
    CSV_FIELDS,
    KNOWN_LIMITATION_CATEGORIES,
    NO_SPEECH,
    aggregate_emotion,
    binary_metrics,
    breakdowns,
    build_report,
    concat_for_latency,
    confusion_matrix,
    corpus_wer,
    evaluate,
    main,
    most_severe,
    run_clip,
    summarise,
    validate_dataset,
    wer,
    write_reports,
)
from pipeline.asr_service import MockASRService
from pipeline.factory import ModelStatus, PipelineRuntime
from pipeline.moderation_pipeline import ModerationPipeline
from pipeline.ser_service import MockSERInference
from pipeline.toxicity_service import MockToxicityInference

KIT_DIR = Path(__file__).resolve().parents[2] / "shield_models" / "live_eval"
SR = 16_000


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _tone(seconds: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _write_clip(data: Path, name: str, seconds: float = 1.5, sr: int = SR) -> None:
    (data / "clips").mkdir(parents=True, exist_ok=True)
    sf.write(str(data / "clips" / name), _tone(seconds) if sr == SR else _tone(seconds)[: int(seconds * sr)],
             sr, subtype="PCM_16")


def _write_annotations(data: Path, rows: list[dict], header=ANNOTATION_FIELDS) -> None:
    with (data / "annotations.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def _row(file: str, transcript="hello there", emotion=None, toxic=None) -> dict:
    speaker, mic, noise, *rest = file[:-4].split("_")
    category = "_".join(rest[:-1])
    defaults = {"calm_clean": ("neutral", 0), "angry_toxic": ("angry", 1), "calm_toxic": ("neutral", 1),
                "angry_clean": ("angry", 0)}.get(category, (category, 0))
    return {"file": file, "speaker": speaker, "transcript": transcript,
            "emotion": emotion or defaults[0], "toxic": defaults[1] if toxic is None else toxic,
            "mic": mic, "noise": noise}


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Two speakers, four valid clips."""
    names = ["amy_laptop_quiet_calm_clean_01.wav", "amy_laptop_quiet_angry_toxic_21.wav",
             "bob_headset_noisy_calm_toxic_33.wav", "bob_headset_noisy_angry_clean_11.wav"]
    for name in names:
        _write_clip(tmp_path, name)
    _write_annotations(tmp_path, [
        _row(names[0], "Can you send me the notes?"),
        _row(names[1], "Shut up, you useless idiot!"),
        _row(names[2], "Honestly, you are a complete idiot."),
        _row(names[3], "Just answer the question for once!"),
    ])
    return tmp_path


class _AlwaysSpeech:
    def is_speech_chunk(self, pcm, sample_rate=SR):
        return True, 1.0


def _pipeline(emotion="angry", confidence=0.9, label="toxic", tox_conf=0.95,
              transcript="shut up you useless idiot") -> ModerationPipeline:
    return ModerationPipeline(
        ser=MockSERInference(forced_emotion=emotion, forced_confidence=confidence, simulated_latency_ms=0),
        asr=MockASRService(forced_transcript=transcript, simulated_latency_ms=0),
        toxicity=MockToxicityInference(forced_label=label, forced_confidence=tox_conf, simulated_latency_ms=0),
    )


def _runtime(pipeline: ModerationPipeline) -> PipelineRuntime:
    models = {s: ModelStatus(loaded=True, implementation="Mock", mock=True) for s in ("ser", "asr", "toxicity")}
    return PipelineRuntime(mode="mock", models=models, pipeline=pipeline)


# ── Validation ─────────────────────────────────────────────────────────────────

def test_valid_dataset_has_no_errors(dataset: Path):
    annotations, issues = validate_dataset(dataset)
    assert [a.file for a in annotations] == sorted(a.file for a in annotations)
    assert len(annotations) == 4
    assert not [i for i in issues if i.severity == "error"]
    calm_toxic = next(a for a in annotations if a.category == "calm_toxic")
    assert (calm_toxic.emotion, calm_toxic.toxic, calm_toxic.expected_actions) == ("neutral", 1, ("allow",))


def test_validation_reports_missing_files_and_bad_labels(tmp_path: Path):
    _write_clip(tmp_path, "amy_laptop_quiet_sad_44.wav")
    _write_clip(tmp_path, "amy_laptop_quiet_happy_50.wav")
    _write_clip(tmp_path, "amy_laptop_quiet_fearful_40.wav")
    _write_clip(tmp_path, "amy_laptop_quiet_calm_clean_02.wav", seconds=0.2)
    _write_clip(tmp_path, "amy_laptop_quiet_angry_clean_12.wav")  # no row
    _write_annotations(tmp_path, [
        _row("amy_laptop_quiet_sad_44.wav", emotion="melancholy"),          # bad emotion
        _row("amy_laptop_quiet_happy_50.wav", toxic=2),                      # bad toxic
        _row("amy_laptop_quiet_fearful_40.wav") | {"mic": "headset"},        # contradicts name
        _row("amy_laptop_quiet_calm_clean_01.wav"),                          # missing file
        _row("amy_laptop_quiet_calm_clean_02.wav"),                          # too short
        {**_row("amy_laptop_quiet_sad_44.wav")},                             # duplicate
        {"file": "random.wav", "speaker": "amy", "transcript": "x", "emotion": "sad",
         "toxic": 0, "mic": "laptop", "noise": "quiet"},                     # bad name
    ])
    annotations, issues = validate_dataset(tmp_path)
    assert annotations == []
    messages = {(i.file, i.severity, i.message.split(" ")[0]) for i in issues}
    assert ("amy_laptop_quiet_sad_44.wav", "error", "emotion") in messages
    assert ("amy_laptop_quiet_happy_50.wav", "error", "toxic") in messages
    assert ("amy_laptop_quiet_fearful_40.wav", "error", "mic") in messages
    assert ("amy_laptop_quiet_calm_clean_01.wav", "error", "clip") in messages
    assert ("amy_laptop_quiet_calm_clean_02.wav", "error", "only") in messages
    assert ("amy_laptop_quiet_sad_44.wav", "error", "duplicate") in messages
    assert ("random.wav", "error", "file") in messages
    assert ("amy_laptop_quiet_angry_clean_12.wav", "warning", "clip") in messages


def test_validation_warns_on_hand_corrected_labels_and_resampled_audio(tmp_path: Path):
    _write_clip(tmp_path, "amy_laptop_quiet_calm_clean_01.wav", sr=44_100)
    _write_annotations(tmp_path, [_row("amy_laptop_quiet_calm_clean_01.wav", emotion="angry")])
    annotations, issues = validate_dataset(tmp_path)
    assert len(annotations) == 1 and annotations[0].emotion == "angry"
    assert {i.severity for i in issues} == {"warning"}
    assert any("44100 Hz" in i.message for i in issues)
    assert any("differ from calm_clean defaults" in i.message for i in issues)


def test_validation_rejects_wrong_header_and_missing_csv(tmp_path: Path):
    assert validate_dataset(tmp_path)[1][0].message.startswith("not found")
    _write_annotations(tmp_path, [], header=("file", "label"))
    annotations, issues = validate_dataset(tmp_path)
    assert annotations == [] and "header" in issues[0].message


def test_validate_only_cli_exit_codes(dataset: Path, tmp_path: Path):
    assert main(["--data", str(dataset), "--validate-only"]) == 0
    os.remove(dataset / "clips" / "amy_laptop_quiet_calm_clean_01.wav")
    assert main(["--data", str(dataset), "--validate-only"]) == 1


# ── Metric maths ───────────────────────────────────────────────────────────────

def test_wer():
    assert wer("the cat sat", "the cat sat") == 0.0
    assert wer("the cat sat", "the cat sat down") == pytest.approx(1 / 3)   # insertion
    assert wer("the cat sat", "the bat sat") == pytest.approx(1 / 3)        # substitution
    assert wer("the cat sat", "cat sat") == pytest.approx(1 / 3)            # deletion
    assert wer("Shut up, you idiot!", "shut up you idiot") == 0.0          # case + punctuation
    assert wer("I can't go", "i can’t go") == 0.0                           # apostrophes
    assert wer("hello there", "") == 1.0
    # Corpus WER weights by reference length: (1 + 0) / (2 + 4).
    assert corpus_wer([("a b", "a"), ("c d e f", "c d e f")]) == pytest.approx(1 / 6)
    assert corpus_wer([]) is None


def test_binary_metrics():
    m = binary_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["accuracy"] == 0.6
    nothing_predicted = binary_metrics([1, 0], [0, 0])
    assert nothing_predicted["precision"] is None and nothing_predicted["recall"] == 0.0
    assert nothing_predicted["f1"] is None
    assert binary_metrics([1, 0], [0, 1])["f1"] == 0.0


def test_confusion_matrix_has_a_column_for_unpredicted_clips():
    cm = confusion_matrix(["angry", "angry", "neutral", "sad"], ["angry", "neutral", "neutral", NO_SPEECH],
                          ("neutral", "angry", "sad"))
    assert cm["columns"] == ["neutral", "angry", "sad", NO_SPEECH]
    assert cm["matrix"]["angry"] == {"neutral": 1, "angry": 1, "sad": 0, NO_SPEECH: 0}
    assert cm["matrix"]["sad"][NO_SPEECH] == 1
    assert cm["accuracy"] == 0.5
    assert cm["per_class"]["neutral"] == {"support": 1, "precision": 0.5, "recall": 1.0}
    assert cm["per_class"]["sad"]["precision"] is None


def test_clip_emotion_is_argmax_of_mean_chunk_probabilities():
    # One confident angry chunk loses to two moderately sad ones.
    label, mean = aggregate_emotion([
        {"angry": 0.9, "sad": 0.1}, {"angry": 0.2, "sad": 0.8}, {"angry": 0.3, "sad": 0.7},
    ])
    assert label == "sad" and mean["sad"] == pytest.approx(0.5333, abs=1e-4)
    assert aggregate_emotion([{"fear": 0.6, "neutral": 0.4}])[0] == "fearful"   # mock alias
    assert aggregate_emotion([]) == (NO_SPEECH, {})


def test_clip_action_is_most_severe_decision():
    assert most_severe([]) == "allow"
    assert most_severe(["warn", "mute", "mask"]) == "mute"
    assert most_severe(["warn", "flag_for_review"]) == "flag_for_review"


# ── Aggregation over clips ─────────────────────────────────────────────────────

def _record(category="angry_toxic", action="mute", speech=10, asr=2, triggered=4, **kw) -> dict:
    expected = {"calm_clean": ("allow",), "angry_toxic": ("mask", "mute"), "calm_toxic": ("allow",),
                "angry_clean": ("warn",)}[category]
    base = {
        "file": f"x_{category}.wav", "speaker": "amy", "mic": "laptop", "noise": "quiet", "category": category,
        "emotion_true": "angry", "emotion_pred": "angry", "ser_correct": 1, "toxic_true": 1,
        "toxic_pred_gt_text": 1, "p_toxic_gt_text": 0.9, "toxic_pred_asr_text": 1, "p_toxic_asr_text": 0.9,
        "toxic_pred_pipeline": 1, "action": action, "expected_actions": "|".join(expected),
        "action_correct": int(action in expected), "chunks": speech + 2, "speech_chunks": speech,
        "triggered_chunks": triggered, "asr_calls": asr, "asr_debounced": triggered - asr,
        "any_trigger": int(triggered > 0), "transcript_gt": "a b c d", "transcript_asr": "a b c d",
        "asr_failed": 0, "wer": 0.0, "transcript_pipeline": "", "audio_s": 5.0, "wall_ms": 500.0,
        "full_asr_ms": 100.0, "mean_scores": {},
        "chunk_results": [{"speech": True, "ser_ms": 20.0, "action": None, "asr_ms": None,
                           "toxicity_ms": None, "total_ms": None}],
    }
    return base | kw


def test_summary_counts_savings_trigger_rate_and_known_limitation():
    records = [
        _record("angry_toxic", "mute"),
        _record("calm_clean", "allow", speech=10, asr=0, triggered=0, toxic_true=0, toxic_pred_pipeline=0,
                emotion_true="neutral", emotion_pred="neutral"),
        _record("calm_toxic", "allow", speech=10, asr=0, triggered=0, toxic_pred_pipeline=0,
                emotion_true="neutral", emotion_pred="angry", ser_correct=0),
        _record("calm_toxic", "mask", speech=10, asr=2, triggered=2),
    ]
    s = summarise(records)
    assert s["compute"]["savings"] == pytest.approx(1 - 4 / 40)
    assert s["trigger_rate"]["per_speech_chunk"] == pytest.approx(6 / 40)
    assert s["trigger_rate"]["per_clip"] == 0.5
    assert s["actions"]["accuracy"] == 0.75                          # calm_toxic→mask is "wrong" by design
    assert s["actions"]["accuracy_excluding_known_limitations"] == 1.0
    assert s["actions"]["calm_toxic_caught"] == 0.5
    assert s["actions"]["counts"]["calm_toxic"]["mask"] == 1
    assert s["toxicity"]["pipeline"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["ser"]["accuracy"] == 0.75
    assert "calm_toxic" in KNOWN_LIMITATION_CATEGORIES

    by = breakdowns(records + [_record(speaker="bob", wer=0.5, transcript_asr="a b")])
    assert set(by) == {"speaker", "mic", "noise", "category"}
    assert by["speaker"]["bob"]["clips"] == 1 and by["speaker"]["bob"]["wer"] == 0.5
    assert by["category"]["calm_toxic"]["action_accuracy"] == 0.5


def test_summary_of_no_clips():
    assert summarise([]) == {"clips": 0}


# ── Live path with the mock pipeline ───────────────────────────────────────────

def test_run_clip_transcribes_whole_utterance():
    pcm = (_tone(3.0) * 32767).astype("<i2").tobytes()
    run = asyncio.run(run_clip(_pipeline(), pcm, "live_eval_test", vad=_AlwaysSpeech()))
    assert len(run.chunks) == 11                        # 12 frames of 250 ms → 11 overlapping 500 ms chunks
    assert len(run.speech_chunks) == 11
    assert all(c.triggered for c in run.speech_chunks)
    # One 3 s utterance (< the 4 s max) → one ASR call when the clip ends.
    assert run.asr_calls == 1 and len(run.decisions) == 1
    assert run.decisions[0] is run.chunks[-1]            # decision lands on the utterance's last chunk
    assert run.pipeline_toxic == 1 and run.action in ("mask", "mute")
    # D22 coverage: the one utterance is shown, and as a flagged one also before D22.
    assert run.utterances == 1 and len(run.shown) == 1 and len(run.shown_flagged_only) == 1


def test_coverage_counts_clean_transcripts_only_in_live_transcript_mode():
    from evaluation.live_eval import _coverage  # noqa: PLC0415

    records = [
        {"transcript_gt": "see you at eight", "utterances": 2, "transcripts_shown": 1,
         "transcripts_shown_flagged_only": 0, "transcript_shown": "see you at eight",
         "transcript_shown_flagged_only": ""},
        {"transcript_gt": "you idiot", "utterances": 1, "transcripts_shown": 1,
         "transcripts_shown_flagged_only": 1, "transcript_shown": "you idiot",
         "transcript_shown_flagged_only": "you idiot"},
    ]
    cov = _coverage(records)
    assert (cov["utterances"], cov["shown"], cov["shown_flagged_only"]) == (3, 2, 1)
    assert (cov["coverage"], cov["coverage_flagged_only"]) == (0.6667, 0.3333)
    assert cov["wer_shown"] == 0.0 and cov["wer_shown_flagged_only"] == 0.6667
    assert cov["clips_with_a_shown_transcript_flagged_only"] == 1


def test_run_clip_follows_legacy_asr_debounce(monkeypatch):
    from config.settings import settings

    monkeypatch.setattr(settings, "PIPELINE_ASR_SEGMENTATION", "debounce")
    pcm = (_tone(3.0) * 32767).astype("<i2").tobytes()
    run = asyncio.run(run_clip(_pipeline(), pcm, "live_eval_test", vad=_AlwaysSpeech()))
    # The debounce sends ASR only once ≥ 1 s of new audio exists, so far fewer calls than chunks.
    assert 0 < run.asr_calls < len(run.speech_chunks)
    assert run.asr_calls + run.asr_debounced == 11
    assert len(run.decisions) == run.asr_calls
    assert run.pipeline_toxic == 1 and run.action in ("mask", "mute")


def test_run_clip_skips_silence():
    class _NeverSpeech:
        def is_speech_chunk(self, pcm, sample_rate=SR):
            return False, 0.0

    pcm = (_tone(1.0) * 32767).astype("<i2").tobytes()
    run = asyncio.run(run_clip(_pipeline(), pcm, "live_eval_test", vad=_NeverSpeech()))
    assert run.chunks and not run.speech_chunks and run.asr_calls == 0 and run.action == "allow"


def test_end_to_end_report_with_mock_pipeline(dataset: Path, tmp_path: Path):
    annotations, issues = validate_dataset(dataset)
    runtime = _runtime(_pipeline(transcript="Shut up, you useless idiot!"))
    records = asyncio.run(evaluate(annotations, dataset, runtime, vad=_AlwaysSpeech(), progress=False))
    assert len(records) == 4
    toxic_clip = next(r for r in records if r["category"] == "angry_toxic")
    assert toxic_clip["wer"] == 0.0 and toxic_clip["action_correct"] == 1
    assert toxic_clip["emotion_pred"] == "angry" and toxic_clip["ser_correct"] == 1

    report = build_report(records, issues, runtime, dataset, hardware="test-cpu")
    assert report["metrics"]["clips"] == 4
    assert report["pipeline"]["mode"] == "mock"
    assert report["pipeline_config"]["mute_fusion_threshold"] > 0
    assert set(report["breakdowns"]["speaker"]) == {"amy", "bob"}

    paths = write_reports(tmp_path / "results", records, report)
    with paths["per_clip_csv"].open() as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == CSV_FIELDS and len(rows) == 4
    per_clip = json.loads(paths["per_clip_json"].read_text())
    assert per_clip[0]["chunk_results"]
    assert json.loads(paths["summary_json"].read_text())["metrics"]["clips"] == 4
    summary_md = paths["summary_md"].read_text()
    assert "Mock pipeline" in summary_md and "## By speaker" in summary_md and "confusion matrix" in summary_md


def test_cli_runs_in_mock_mode(dataset: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PIPELINE_MODE", "mock")
    out = tmp_path / "out"
    assert main(["--data", str(dataset), "--out", str(out), "--limit", "2"]) == 0
    assert json.loads((out / "summary.json").read_text())["metrics"]["clips"] == 2


# ── Concatenation for decision_latency.py ──────────────────────────────────────

def test_concat_for_latency_joins_chosen_categories(dataset: Path, tmp_path: Path):
    annotations, _ = validate_dataset(dataset)
    out, n = concat_for_latency(annotations, dataset, tmp_path / "lat", ["angry_toxic", "angry_clean"], gap_s=0.5)
    assert n == 2 and out.name == "concat_angry_clean+angry_toxic.wav"
    audio, sr = sf.read(str(out))
    assert sr == SR and len(audio) == int(2 * 1.5 * SR + 0.5 * SR)
    with pytest.raises(ValueError):
        concat_for_latency(annotations, dataset, tmp_path / "lat", ["happy"])
    assert main(["--data", str(dataset), "--concat-for-latency", str(tmp_path / "cli"),
                 "--categories", "calm_toxic"]) == 0
    assert (tmp_path / "cli" / "concat_calm_toxic.wav").is_file()


# ── Recording kit ──────────────────────────────────────────────────────────────

@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_record_sh_output_passes_validation(tmp_path: Path):
    """The tracked recorder (dry run, tone instead of mic) writes data live_eval accepts."""
    prompts = tmp_path / "prompts.tsv"
    prompts.write_text("calm_clean\tCan everyone hear me clearly now?\n"
                       "angry_toxic\tShut up, you \"useless\" idiot!\n")
    data = tmp_path / "data"
    env = os.environ | {"DRY_RUN": "1", "RECORD_KEYS_FROM_STDIN": "1", "LIVE_EVAL_DIR": str(data),
                        "LIVE_EVAL_PROMPTS": str(prompts), "SHIELD_PY": sys.executable}
    result = subprocess.run(["bash", str(KIT_DIR / "record.sh"), "amy", "laptop", "quiet"],
                            input="\n\n\n\n", env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    annotations, issues = validate_dataset(data)
    assert not issues
    assert [a.file for a in annotations] == ["amy_laptop_quiet_angry_toxic_02.wav",
                                             "amy_laptop_quiet_calm_clean_01.wav"]
    assert annotations[0].transcript == 'Shut up, you "useless" idiot!'
    assert (annotations[0].emotion, annotations[0].toxic) == ("angry", 1)


def test_gain_db_attenuates_clip_and_is_reported(dataset: Path):
    audio = _tone(1.0)
    assert np.allclose(apply_gain(audio, -12.0), audio * 10 ** (-12 / 20), atol=1e-6)
    assert apply_gain(audio, 0.0) is audio

    annotations, issues = validate_dataset(dataset)
    runtime = _runtime(_pipeline(transcript="Shut up, you useless idiot!"))
    records = asyncio.run(evaluate(annotations, dataset, runtime, vad=_AlwaysSpeech(), progress=False,
                                   gain_db=-12.0))
    report = build_report(records, issues, runtime, dataset, hardware="test-cpu", gain_db=-12.0)
    assert report["input_gain_db"] == -12.0 and "vad_engine" in report
    assert report["metrics"]["wer"]["pipeline"] is not None
    assert report["metrics"]["compute"]["clips_with_speech"] == len(records)


def test_binary_ser_head_is_scored_as_aggressive_vs_not():
    """D24: a binary SER head's clips are scored against the annotation mapped to aggressive / non_aggressive."""
    from evaluation.live_eval import ser_confusion

    records = [
        {"emotion_true": "angry", "emotion_pred": "aggressive"},
        {"emotion_true": "disgust", "emotion_pred": "non_aggressive"},
        {"emotion_true": "neutral", "emotion_pred": "non_aggressive"},
        {"emotion_true": "happy", "emotion_pred": "aggressive"},
    ]
    res = ser_confusion(records)
    assert res["labels"] == ["aggressive", "non_aggressive"]
    assert res["accuracy"] == 0.5
    assert res["per_class"]["aggressive"]["recall"] == 0.5
    seven = ser_confusion([{"emotion_true": "angry", "emotion_pred": "angry"}])
    assert seven["accuracy"] == 1.0 and "angry" in seven["labels"]
