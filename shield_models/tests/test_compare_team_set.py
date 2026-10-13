"""Tests for scoring the toxicity systems on the team's public live test set (no model needed)."""

from __future__ import annotations

import pandas as pd


class TestCompareOnTeamSet:
    def test_scores_every_clip_on_both_transcripts(self, tmp_path, monkeypatch):
        from shield_models.live_eval import compare_on_team_set as cmp
        from shield_models.toxicity.systems import ToxicitySystem

        rows = [("natural_toxic", 1, "you idiot", "you idiot", 1, 0.9, 1, 0.8),
                ("natural_clean", 0, "nice day", "", 0, 0.1, 0, 0.0),
                ("angry_clean", 0, "i am angry", "i am angry", 1, 0.7, 1, 0.7),
                ("natural_toxic", 1, "shut up idiot", "shut up", 0, 0.3, 0, 0.2)]
        cols = ["category", "toxic_true", "transcript_gt", "transcript_asr", "toxic_pred_gt_text",
                "p_toxic_gt_text", "toxic_pred_asr_text", "p_toxic_asr_text"]
        per_clip = pd.DataFrame(rows, columns=cols)
        per_clip.insert(0, "file", [f"c{i}.wav" for i in range(len(rows))])
        per_clip.to_csv(tmp_path / "per_clip.csv", index=False)

        def fake(name):
            return ToxicitySystem(name, 0.5, "fake", None, lambda text: 0.9 if "idiot" in text else 0.1)
        monkeypatch.setattr(cmp, "load_system", fake)

        report = cmp.run(tmp_path / "per_clip.csv", tmp_path / "out", ["rebuilt"])
        assert report["n_clips"] == 4 and report["n_toxic"] == 2
        assert report["metrics"]["rebuilt"]["gt"]["all"]["f1_toxic"] == 1.0
        assert report["metrics"]["rebuilt"]["asr"]["all"]["recall_toxic"] == 0.5  # "shut up" lost "idiot"
        assert report["metrics"]["main"]["gt"]["cremad"]["false_positive_rate"] == 1.0
        paired = report["paired_vs_main"]["rebuilt"]["gt"]
        assert (paired["a_right_b_wrong"], paired["b_right_a_wrong"]) == (2, 0)
        out = pd.read_csv(tmp_path / "out" / "per_clip_compare.csv", keep_default_na=False)
        assert len(out) == 4 and out.loc[1, "p_rebuilt_asr"] == 0.0  # empty ASR text is non-toxic
        assert "| rebuilt | gt | all | 1.000 |" in (tmp_path / "out" / "compare.md").read_text()
