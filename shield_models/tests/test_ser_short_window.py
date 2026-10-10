"""
Tests for the live SER trigger simulation (``shield_models.ser.live_trigger``)
and the short-window training inputs of ``train_ser``. Synthetic data only.
"""

from __future__ import annotations

import numpy as np
import pytest

from shield_models.preprocessing.ser_datasets import LABELS
from shield_models.ser import live_trigger as lt

SR = 16_000
ANGRY, NEUTRAL = LABELS.index("angry"), LABELS.index("neutral")


def _probs(angry_scores):
    """Rows with P(angry) = s and the rest on neutral."""
    rows = np.zeros((len(angry_scores), len(LABELS)))
    rows[:, ANGRY] = angry_scores
    rows[:, NEUTRAL] = 1.0 - np.asarray(angry_scores)
    return rows


def test_chunk_ends_follow_the_live_chunker():
    # 0.5 s chunks every 0.25 s; a trailing partial chunk is not emitted.
    assert lt.chunk_ends(SR) == [8000, 12000, 16000]
    assert lt.chunk_ends(SR + 3999) == [8000, 12000, 16000]
    assert lt.chunk_ends(7999) == []


def test_analysis_window_ends_at_chunk_and_clamps_at_stream_start():
    audio = np.arange(2 * SR, dtype=np.float32)
    win = lt.analysis_window(audio, 12_000, 1.0)
    assert len(win) == 12_000 and win[-1] == 11_999  # only 0.75 s exist before the end
    win = lt.analysis_window(audio, 32_000, 1.0)
    assert len(win) == SR and win[0] == 16_000


def test_energy_vad_matches_backend_threshold():
    assert lt.is_speech(np.full(8000, 0.02, np.float32))
    assert not lt.is_speech(np.full(8000, 0.01, np.float32))


def test_level_gain_makes_quiet_recordings_pass_the_vad():
    quiet = np.zeros(2 * SR, np.float32)
    quiet[SR:] = 0.005 * np.sin(np.arange(SR) / 5.0)   # RAVDESS-like level, below VAD_RMS
    gain = lt.level_gain(quiet)
    assert not lt.is_speech(quiet[-SR // 2:])
    assert lt.is_speech(quiet[-SR // 2:], gain)
    assert not lt.is_speech(quiet[:SR // 2], gain)        # silence stays silence
    _, speech, _ = lt.stream_logits(None, quiet, [])
    assert speech.tolist() == [False, False, False, True, True, True, True]


def test_single_rule_fires_on_any_chunk_above_threshold():
    fired = lt.chunk_triggers(_probs([0.3, 0.6, 0.2]), lt.Rule("single", 0.5))
    assert fired.tolist() == [False, True, False]


def test_mean_rule_needs_n_chunks_and_smooths_spikes():
    rule = lt.Rule("mean", 0.5, n=3)
    assert not lt.chunk_triggers(_probs([0.9, 0.9]), rule).any()          # too short
    assert not lt.chunk_triggers(_probs([0.2, 0.9, 0.2, 0.2]), rule).any()  # one spike
    assert lt.chunk_triggers(_probs([0.6, 0.6, 0.6]), rule).tolist() == [False, False, True]


def test_k_of_n_rule_counts_hits_in_the_last_n_chunks():
    rule = lt.Rule("kofn", 0.5, n=3, k=2)
    assert lt.chunk_triggers(_probs([0.6, 0.1, 0.6, 0.1]), rule).tolist() == [False, False, True, False]
    assert not lt.chunk_triggers(_probs([0.6, 0.1, 0.1, 0.6]), rule).any()


def test_rule_uses_the_strongest_aggression_class():
    probs = np.zeros((1, len(LABELS)))
    probs[0, LABELS.index("fearful")] = 0.55
    probs[0, NEUTRAL] = 0.45
    assert lt.chunk_triggers(probs, lt.Rule("single", 0.5)).tolist() == [True]


def _record(label, angry_scores, corpus="ravdess"):
    n = len(angry_scores)
    logits = np.log(np.clip(_probs(angry_scores), 1e-9, None))
    return {"label": label, "corpus": corpus, "ends": np.array(lt.chunk_ends(SR // 4 * (n + 1))),
            "speech": np.ones(n, bool), "logits": {"0.5": logits}}


def test_evaluate_rule_reports_utterance_and_chunk_rates():
    records = [_record("angry", [0.2, 0.8, 0.8]), _record("angry", [0.1, 0.1, 0.1]),
               _record("neutral", [0.9, 0.1, 0.1]), _record("sad", [0.1, 0.1, 0.1], "tess")]
    single = lt.evaluate_rule(records, "0.5", lt.Rule("single", 0.5))
    assert single["utt_recall"] == 0.5 and single["utt_false_trigger"] == 0.5
    assert single["chunk_recall"] == pytest.approx(2 / 6, abs=1e-4)
    assert single["first_trigger_s"] == 0.75   # second chunk ends at 0.75 s
    assert single["per_emotion"]["neutral"] == 1.0 and single["per_emotion"]["sad"] == 0.0
    assert single["utt_false_trigger_tess"] == 0.0
    mean = lt.evaluate_rule(records, "0.5", lt.Rule("mean", 0.5, n=2))
    assert mean["utt_false_trigger"] == 0.0 and mean["utt_recall"] == 0.5


def test_pick_prefers_lowest_false_trigger_above_recall_floor():
    rows = [{"utt_recall": 0.95, "utt_false_trigger": 0.3}, {"utt_recall": 0.85, "utt_false_trigger": 0.0},
            {"utt_recall": 0.92, "utt_false_trigger": 0.2}]
    assert lt.pick(rows, 0.9)["utt_false_trigger"] == 0.2
    assert lt.pick(rows, 0.99) is None


def test_random_crops_are_short_and_pass_the_vad():
    pytest.importorskip("torch")
    from shield_models.training.train_ser import random_crops

    audio = np.zeros(3 * SR, np.float32)
    audio[SR:2 * SR] = 0.2 * np.sin(np.arange(SR) / 5.0)   # speech only in the middle second
    crops = random_crops(audio, 6, (0.5, 1.0), np.random.default_rng(0))
    assert len(crops) == 6
    for c in crops:
        assert 0.5 * SR <= len(c) <= SR
        assert lt.is_speech(c[-SR // 2:])


def test_live_windows_cover_every_speech_chunk():
    pytest.importorskip("torch")
    from shield_models.training.train_ser import live_windows

    audio = np.full(2 * SR, 0.1, np.float32)
    audio[:SR] = 0.0
    wins = live_windows(audio, 1.0)
    # Chunks end every 0.25 s from 0.5 s; those ending at <= 1.0 s hold only silence.
    assert len(wins) == 4 and all(len(w) == SR for w in wins)
    assert len(live_windows(audio[:4000], 1.0)) == 1   # shorter than a chunk: whole clip
