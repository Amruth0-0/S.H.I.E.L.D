"""
Tests for the out-of-domain CREMA-D SER validation split
(``ser_datasets cremad-val``) and its guard in ``live_trigger``.

Synthetic file names and empty WAV placeholders only; nothing is downloaded.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from shield_models.preprocessing import ser_datasets as sd
from shield_models.ser import live_trigger as lt

EMOS = ("NEU", "HAP", "SAD", "ANG", "FEA", "DIS")
SENTENCES = ("DFA", "IEO", "IWL", "TSI")


def _names(actors, sentences=SENTENCES):
    return [f"{a}_{s}_{e}_XX.wav" for a in actors for s in sentences for e in EMOS]


def _annotations(path: Path, speakers) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "speaker", "transcript", "emotion", "toxic", "mic", "noise"])
        for s in speakers:
            w.writerow([f"{s}_studio_quiet_calm_clean_01.wav", s, "x", "neutral", 0, "studio", "quiet"])
    return path


def test_parse_cremad_maps_labels_and_speaker_ids():
    assert sd.parse_cremad("1001_DFA_ANG_XX.wav") == {"speaker": "crema1001", "label": "angry",
                                                       "sentence": "DFA"}
    assert sd.parse_cremad("AudioWAV/1091_IEO_FEA_HI.wav")["label"] == "fearful"
    assert sd.parse_cremad("1001_DFA_NEU_XX.wav")["label"] == "neutral"
    assert sd.parse_cremad("1001_DFA_XYZ_XX.wav") is None
    assert sd.parse_cremad("03-01-05-01-02-01-01.wav") is None
    assert set(sd.CREMAD_EMOTIONS.values()) <= set(sd.LABELS)


def test_select_excludes_live_speakers_and_is_deterministic():
    files = ["AudioWAV/" + n for n in _names(["1001", "1002", "1003"])]
    picked = sd.select_cremad_val(files, {"crema1002", "mx00a"}, per_emotion=3, seed=1)
    speakers = {sd.parse_cremad(f)["speaker"] for f in picked}
    assert speakers == {"crema1001", "crema1003"}
    assert len(picked) == 2 * 6 * 3
    assert picked == sd.select_cremad_val(list(reversed(files)), {"crema1002"}, 3, seed=1)
    # Distinct sentences per (actor, emotion) when available.
    for a in ("1001", "1003"):
        for e in EMOS:
            sents = [f.split("_")[1] for f in picked if f.startswith(a) and f"_{e}_" in f]
            assert len(sents) == len(set(sents)) == 3


def test_select_fills_from_repeated_sentences_when_short():
    files = ["1004_IEO_ANG_LO.wav", "1004_IEO_ANG_MD.wav", "1004_IEO_ANG_HI.wav", "1004_DFA_ANG_XX.wav"]
    picked = sd.select_cremad_val(files, set(), per_emotion=3)
    assert len(picked) == 3 and "1004_DFA_ANG_XX.wav" in picked


def test_build_cremad_val_is_validation_only_and_speaker_disjoint(tmp_path):
    wavs = tmp_path / "cremad_val"
    wavs.mkdir()
    for n in _names(["1003", "1004"], ("DFA",)) + ["readme.wav"]:
        (wavs / n).write_bytes(b"")
    clips = sd.build_cremad_val(wavs, tmp_path, {"crema1001"})
    assert len(clips) == 12
    assert {c.split for c in clips} == {"val"} and {c.corpus for c in clips} == {"cremad"}
    assert clips[0].path.startswith("cremad_val/")
    with pytest.raises(ValueError, match="crema1004"):
        sd.build_cremad_val(wavs, tmp_path, {"crema1004"})


def test_manifest_round_trip_keeps_cremad_rows(tmp_path):
    wavs = tmp_path / "cremad_val"
    wavs.mkdir()
    for n in _names(["1003"], ("DFA",)):
        (wavs / n).write_bytes(b"")
    out = sd.write_manifest(sd.build_cremad_val(wavs, tmp_path, set()), tmp_path / "m.csv")
    rows = sd.read_manifest(out, split="val")
    assert len(rows) == 6 and rows[0].speaker == "crema1003"


def test_live_trigger_refuses_live_eval_speakers(tmp_path):
    clips = [sd.Clip("cremad_val/1001_DFA_ANG_XX.wav", "cremad", "crema1001", "angry", "val")]
    manifest = sd.write_manifest(clips, tmp_path / "m.csv")
    ann = _annotations(tmp_path / "annotations.csv", ["crema1001", "crema1002"])
    with pytest.raises(ValueError, match="crema1001"):
        lt.load_val_clips([manifest], ann)
    with pytest.raises(ValueError, match="live-annotations"):
        lt.load_val_clips([manifest], tmp_path / "missing.csv")
    ok = _annotations(tmp_path / "other.csv", ["crema1002"])
    assert len(lt.load_val_clips([manifest], ok)) == 1


def test_live_trigger_keeps_validation_only_guard(tmp_path):
    rows = [sd.Clip("ravdess/Actor_05/a.wav", "ravdess", "ravdess_05", "angry", "val"),
            sd.Clip("live_eval/clips/x.wav", "cremad", "crema1050", "angry", "val")]
    manifest = sd.write_manifest(rows, tmp_path / "m.csv")
    with pytest.raises(ValueError, match="frozen"):
        lt.load_val_clips([manifest], _annotations(tmp_path / "a.csv", []))
    # Several manifests are combined; non-val rows are dropped, not used.
    other = sd.write_manifest([sd.Clip("ravdess/Actor_01/b.wav", "ravdess", "ravdess_01", "sad", "test"),
                               rows[0]], tmp_path / "n.csv")
    assert len(lt.load_val_clips([other, other], None)) == 2
