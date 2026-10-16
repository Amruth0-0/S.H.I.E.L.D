"""Tests for evaluation/public_test_set.py and the public-corpus categories in live_eval."""

import csv

import numpy as np
import pytest
import soundfile as sf

from evaluation.live_eval import UNKNOWN_EMOTION, summarise, validate_dataset
from evaluation.public_test_set import build, cremad_rows, mutox_rows


def _tone(path, seconds=1.0, sr=16_000, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    if channels > 1:
        x = np.stack([x] * channels, axis=1)
    sf.write(str(path), x, sr, subtype="PCM_16")


@pytest.fixture
def corpora(tmp_path):
    cremad = tmp_path / "cremad" / "AudioWAV"
    cremad.mkdir(parents=True)
    for name in ("1001_DFA_ANG_XX", "1001_IEO_NEU_XX", "1002_TIE_DIS_HI", "1002_ITS_FEA_XX"):
        _tone(cremad / f"{name}.wav")
    _tone(cremad / "notes.wav")  # ignored: not a CREMA-D name

    mutox = tmp_path / "mutox"
    (mutox / "clips").mkdir(parents=True)
    _tone(mutox / "clips" / "mutox_abc123_1_2.wav", sr=44_100, channels=2)  # resampled + downmixed
    _tone(mutox / "clips" / "mutox_def456_3_4.wav")
    with (mutox / "selected.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "id", "label", "transcript", "toxicity_types",
                                           "url", "start_ms", "end_ms", "match", "clip_s"])
        w.writeheader()
        w.writerow({"file": "mutox_abc123_1_2.wav", "id": "abc123_1_2", "label": "1",
                    "transcript": "Shut up, you idiot.", "toxicity_types": "Insult",
                    "url": "https://example.org/a.mp3", "start_ms": "1", "end_ms": "2"})
        w.writerow({"file": "mutox_def456_3_4.wav", "id": "def456_3_4", "label": "0",
                    "transcript": "See you tomorrow.", "toxicity_types": "",
                    "url": "https://example.org/b.mp3", "start_ms": "3", "end_ms": "4"})
        w.writerow({"file": "missing.wav", "id": "zzz_5_6", "label": "1", "transcript": "x"})
    return tmp_path / "cremad", mutox


def test_build_writes_a_valid_test_set(tmp_path, corpora):
    cremad, mutox = corpora
    out = tmp_path / "live_eval"
    counts = build(out, list(cremad_rows(cremad)) + list(mutox_rows(mutox)))

    assert counts == {"angry_clean": 1, "calm_clean": 1, "disgust": 1, "fearful": 1,
                      "natural_toxic": 1, "natural_clean": 1}
    annotations, issues = validate_dataset(out)
    assert [i for i in issues if i.severity == "error"] == []
    assert len(annotations) == 6

    by_cat = {a.category: a for a in annotations}
    assert by_cat["angry_clean"].transcript == "Don't forget a jacket"
    assert by_cat["angry_clean"].speaker == "crema1001"
    assert by_cat["disgust"].emotion == "disgust"
    assert by_cat["natural_toxic"].emotion == UNKNOWN_EMOTION and by_cat["natural_toxic"].toxic == 1
    assert by_cat["natural_toxic"].expected_actions == ("mask", "mute")

    # every clip is 16 kHz mono and traceable to its source
    for a in annotations:
        info = sf.info(str(out / "clips" / a.file))
        assert (info.samplerate, info.channels) == (16_000, 1)
    sources = list(csv.DictReader((out / "sources.csv").open()))
    assert {s["corpus"] for s in sources} == {"CREMA-D", "MuTox"}
    assert all(s["licence"] for s in sources)


def test_build_refuses_to_overwrite_without_replace(tmp_path, corpora):
    cremad, _ = corpora
    out = tmp_path / "live_eval"
    build(out, cremad_rows(cremad))
    with pytest.raises(FileExistsError):
        build(out, cremad_rows(cremad))
    assert sum(build(out, cremad_rows(cremad), replace=True).values()) == 4


def test_unknown_emotion_clips_do_not_count_for_ser():
    from tests.test_live_eval import _record

    records = [
        _record("angry_clean", "warn", emotion_true="angry", emotion_pred="angry", toxic_true=0,
                toxic_pred_pipeline=0),
        _record("angry_toxic", "mute", emotion_true=UNKNOWN_EMOTION, emotion_pred="fearful",
                ser_correct=""),
    ]
    records[1]["category"] = "natural_toxic"  # the shared helper only knows the scripted categories
    summary = summarise(records)
    assert summary["ser"]["accuracy"] == 1.0          # only the labelled clip is scored
    assert UNKNOWN_EMOTION not in summary["ser"]["matrix"]
    assert summary["toxicity"]["pipeline"]["tp"] == 1  # but it still counts for toxicity
