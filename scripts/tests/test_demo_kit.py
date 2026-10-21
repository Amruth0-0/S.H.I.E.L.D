"""Tests for scripts/demo: the reel builder (synthetic audio) and rehearse's line matching.

Standard library only, so the scripts CI job runs them without the backend:

    python3 -m unittest discover -s scripts/tests -p 'test_demo_kit.py'
"""

import array
import math
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import build_caller_reel as reel  # noqa: E402
import rehearse  # noqa: E402


def write_tone(path: Path, seconds: float, amplitude: float, rate: int = 16000, channels: int = 1) -> None:
    n = int(seconds * rate)
    frames = array.array("h")
    for i in range(n):
        v = int(amplitude * 32767 * math.sin(2 * math.pi * 220 * i / rate))
        frames.extend([v] * channels)
    if sys.byteorder == "big":
        frames.byteswap()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames.tobytes())


def db(x: float) -> float:
    return 20 * math.log10(x)


class ReelBuilderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.clips = self.tmp / "clips"
        self.clips.mkdir()
        # Quiet angry clip, loud stereo 44.1 kHz disgust clip, natural toxic clip.
        write_tone(self.clips / "crema1001_studio_quiet_angry_clean_01.wav", 2.0, 0.02)
        write_tone(self.clips / "crema1080_studio_quiet_disgust_01.wav", 1.5, 0.9, rate=44100, channels=2)
        write_tone(self.clips / "mxabc_web_natural_natural_toxic_01.wav", 1.0, 0.3)
        (self.tmp / "annotations.csv").write_text(
            "file,speaker,transcript,emotion,toxic,mic,noise\n"
            "crema1001_studio_quiet_angry_clean_01.wav,crema1001,We'll stop soon,angry,0,studio,quiet\n",
            encoding="utf-8")
        self.names = ["crema1001_studio_quiet_angry_clean_01.wav", "crema1080_studio_quiet_disgust_01.wav",
                      "mxabc_web_natural_natural_toxic_01.wav"]
        self.out = self.tmp / "demo" / "caller_reel.wav"

    def test_reel_is_16k_mono_with_gaps_and_cues(self):
        cues = reel.build_reel(self.names, self.clips, self.out, gap_s=3.0)
        with wave.open(str(self.out), "rb") as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()), (16000, 1, 2))
            total = w.getnframes() / 16000
        self.assertAlmostEqual(total, reel.LEAD_S + 2.0 + 3.0 + 1.5 + 3.0 + 1.0 + reel.TAIL_S, places=1)
        self.assertEqual([c.expected for c in cues], ["warn", "warn", "mute"])
        self.assertAlmostEqual(cues[0].start_s, reel.LEAD_S, places=2)
        for a, b in zip(cues, cues[1:]):
            self.assertAlmostEqual(b.start_s - a.end_s, 3.0, places=2)
        self.assertEqual(cues[0].text, "We'll stop soon")
        self.assertIn("1001", cues[0].label)
        self.assertIn("MuTox", cues[2].label)
        # The cue sheet round-trips.
        self.assertEqual(reel.read_cues(reel.cues_path(self.out)), cues)

    def test_each_clip_is_levelled_with_a_peak_cap(self):
        cues = reel.build_reel(self.names, self.clips, self.out)
        audio = reel.read_wav(self.out)
        for cue in cues:
            seg = audio[int(cue.start_s * 16000):int(cue.end_s * 16000)]
            peak = max(abs(s) for s in seg)
            self.assertLessEqual(db(peak), reel.PEAK_DBFS + 0.05)
            # A sine's crest factor is 3 dB, so -20 dBFS RMS fits under the -1 dBFS cap.
            self.assertAlmostEqual(db(reel.rms(seg)), reel.TARGET_DBFS, delta=0.2)
        lead = audio[:int(reel.LEAD_S * 16000)]
        self.assertEqual(max(abs(s) for s in lead), 0.0)

    def test_peak_cap_wins_over_rms_target(self):
        spiky = [0.0] * 1000 + [0.5] + [0.0] * 1000  # tiny RMS, one big peak
        out = reel.normalize(spiky)
        self.assertAlmostEqual(db(max(abs(s) for s in out)), reel.PEAK_DBFS, places=3)
        self.assertEqual(reel.normalize([0.0] * 10), [0.0] * 10)

    def test_expected_action_override_and_errors(self):
        cues = reel.build_reel(["crema1001_studio_quiet_angry_clean_01.wav=warn|flag_for_review"],
                               self.clips, self.out)
        self.assertEqual(cues[0].expected_actions, ("warn", "flag_for_review"))
        with self.assertRaises(FileNotFoundError):
            reel.build_reel(["missing.wav"], self.clips, self.out)
        with self.assertRaises(ValueError):
            reel.expected_for("someone_calm_clean_01.wav")

    def test_cli(self):
        self.assertEqual(reel.main(["--clips", str(self.clips), "--out", str(self.out),
                                    "--use", self.names[0], "--use", self.names[2]]), 0)
        self.assertEqual(len(reel.read_cues(reel.cues_path(self.out))), 2)
        self.assertEqual(reel.main(["--clips", str(self.clips), "--out", str(self.out)]), 1)  # defaults absent

    def test_scenarios_build_with_their_own_expectations(self):
        table = {"one": ("First", (self.names[0] + "=warn", self.names[2] + "=mask|mute")),
                 "two": ("Second", (self.names[1] + "=allow",))}
        original = reel.SCENARIOS.copy()
        reel.SCENARIOS.clear()
        reel.SCENARIOS.update(table)
        self.addCleanup(lambda: (reel.SCENARIOS.clear(), reel.SCENARIOS.update(original)))
        out_dir = self.tmp / "demo"
        built = reel.build_scenarios(["all"], self.clips, out_dir)
        self.assertEqual(list(built), ["one", "two"])
        self.assertEqual([c.expected for c in built["one"]], ["warn", "mask|mute"])
        self.assertEqual(reel.read_cues(reel.cues_path(reel.scenario_path("two", out_dir)))[0].expected, "allow")
        # Scenario reels keep each clip's recorded level (the quiet angry tone stays quiet).
        audio = reel.read_wav(reel.scenario_path("one", out_dir))
        first = built["one"][0]
        seg = audio[int(first.start_s * 16000):int(first.end_s * 16000)]
        self.assertAlmostEqual(max(abs(s) for s in seg), 0.02, delta=0.002)
        with self.assertRaises(ValueError):
            reel.build_scenarios(["nope"], self.clips, out_dir)
        self.assertEqual(reel.main(["--clips", str(self.clips), "--out-dir", str(out_dir), "--scenario", "two"]), 0)
        self.assertEqual(reel.main(["--clips", str(self.clips), "--scenario", "nope"]), 1)

        files = rehearse.select_files(out_dir)
        self.assertEqual([s for _, _, s in files], ["one", "two"])  # no caller reel / presenter here
        self.assertEqual([s for _, _, s in rehearse.select_files(out_dir, ["two"])], ["two"])

    def test_scenario_table(self):
        """Every shipped scenario: 15-18 distinct clips, valid actions, all four actions overall."""
        self.assertGreaterEqual(len(reel.SCENARIOS), 5)
        seen = set()
        for name, (title, clips) in reel.SCENARIOS.items():
            self.assertRegex(name, r"^[a-z0-9_-]+$")
            self.assertTrue(title)
            self.assertTrue(15 <= len(clips) <= 18, f"{name}: {len(clips)} clips")
            files = [c.partition("=")[0] for c in clips]
            self.assertEqual(len(files), len(set(files)), f"{name}: repeated clip")
            for spec in clips:
                file, sep, expected = spec.partition("=")
                self.assertTrue(sep and expected, f"{name}: {spec} has no expected action")
                self.assertTrue(set(expected.split("|")) <= set(rehearse.SEVERITY), spec)
                self.assertRegex(file, r"^(crema\d+|mx[0-9a-f]+)_.*\.wav$")
                seen.update(expected.split("|"))
        self.assertTrue({"allow", "warn", "mask", "mute"} <= seen)

    def test_presenter_join(self):
        takes = []
        for i in range(len(reel.PRESENTER_LINES)):
            takes.append(self.tmp / f"take{i}.wav")
            write_tone(takes[-1], 5.0, 0.05)
        out = self.tmp / "demo" / "presenter_lines.wav"
        cues = reel.build_presenter(takes, out)
        self.assertEqual([c.text for c in cues], [t for _, t in reel.PRESENTER_LINES])
        self.assertEqual(cues[1].expected_actions, ("mask", "mute"))
        # Not levelled: the take's own level is kept.
        audio = reel.read_wav(out)
        seg = audio[int(cues[0].start_s * 16000):int(cues[0].end_s * 16000)]
        self.assertAlmostEqual(max(abs(s) for s in seg), 0.05, delta=0.002)
        with self.assertRaises(ValueError):
            reel.build_presenter(takes[:1], out)


class RehearseMatchingTest(unittest.TestCase):
    cues = [reel.Cue(1.0, 3.0, "warn", "caller: CREMA-D actor 1, angry", "a.wav", "line one"),
            reel.Cue(6.0, 8.0, "mask|mute", "presenter line 2", "take2.wav", "You are a useless idiot."),
            reel.Cue(11.0, 13.0, "allow", "presenter line 3", "take3.wav", "Great match.")]

    def test_decisions_go_to_their_line(self):
        chunks = [
            {"start_ms": 1250, "speech": True, "scores": {"angry": 0.8, "neutral": 0.2}},
            {"start_ms": 2750, "speech": True, "scores": {"angry": 0.6, "neutral": 0.4},
             "action": "warn", "transcript": "line one", "toxicity_label": "safe",
             "toxicity_confidence": 0.99, "total_ms": 900.0},
            {"start_ms": 5600, "speech": True, "scores": {"neutral": 0.9}},  # 0.4 s early: still line 2
            {"start_ms": 8250, "speech": True, "scores": {"neutral": 0.9},
             "action": "mask", "transcript": "you are a useless idiot", "toxicity_label": "toxic",
             "toxicity_confidence": 0.93, "total_ms": 1200.0},
            {"start_ms": 8500, "speech": True, "scores": {"neutral": 0.9},
             "action": "warn", "transcript": "", "total_ms": 300.0},
        ]
        r = rehearse.attribute(self.cues, chunks)
        self.assertEqual([x.action for x in r], ["warn", "mask", "allow"])
        self.assertEqual([x.passed for x in r], [True, True, True])
        self.assertEqual(r[0].emotion, "angry")
        self.assertEqual(r[1].transcript, "you are a useless idiot")
        self.assertEqual(r[1].max_latency_ms, 1200.0)
        self.assertEqual(r[2].emotion, "-")

    def test_failures_get_a_suggestion(self):
        used = ["crema1001_studio_quiet_angry_clean_01.wav"]
        caller = reel.Cue(1.0, 3.0, "warn", "caller: CREMA-D actor 1001, angry", used[0], "x")
        r = rehearse.attribute([caller], [{"start_ms": 1500, "action": "allow", "transcript": "x"}])[0]
        self.assertFalse(r.passed)
        self.assertIn(f"--use {reel.ALTERNATES['warn'][0]}", rehearse.suggestion(r, used))

        timeout = rehearse.attribute([caller], [{"start_ms": 1500, "action": "flag_for_review"}])[0]
        self.assertIn("timed out", rehearse.suggestion(timeout, used))

        silent = rehearse.attribute(self.cues[1:2], [])[0]
        self.assertEqual(silent.action, "allow")
        self.assertIn("nothing was transcribed", rehearse.suggestion(silent, []))

        flagged = rehearse.attribute(self.cues[2:], [{"start_ms": 12000, "action": "warn"}])[0]
        self.assertIn("calm line was flagged", rehearse.suggestion(flagged, []))

        in_scenario = rehearse.suggestion(r, used, scenario="gaming")
        self.assertIn("SCENARIOS['gaming']", in_scenario)
        self.assertIn(used[0], in_scenario)


if __name__ == "__main__":
    unittest.main()
