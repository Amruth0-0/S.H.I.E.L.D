"""ModerationEvent toxicity ``score`` is P(toxic), whatever the label."""

from types import SimpleNamespace

import pytest

from views.moderation_events import moderation_event_payload, toxicity_score


@pytest.mark.parametrize(
    "label, confidence, expected",
    [
        ("safe", 0.999, 0.001),      # confidence is P(safe) = 1 - P(toxic)
        ("offensive", 0.62, 0.62),
        ("toxic", 0.91, 0.91),
        ("unknown", 0.0, 0.0),        # nothing was scored
    ],
)
def test_toxicity_score(label, confidence, expected):
    assert toxicity_score(label, confidence) == pytest.approx(expected)


def test_payload_carries_score_and_keeps_label_confidence():
    record = SimpleNamespace(
        session_id="s", timestamp=0.0, emotion="angry", emotion_confidence=0.54,
        toxicity_label="safe", toxicity_confidence=0.998, transcript="let's meet at the library",
        action="warn", reason="", fusion_score=0.216, total_latency_ms=1.0,
    )
    tox = moderation_event_payload(record, event_id="1", start_sec=0.0, end_sec=1.0)["toxicity"]
    assert tox["confidence"] == 0.998
    assert tox["score"] == pytest.approx(0.002)
    assert tox["isToxic"] is False
