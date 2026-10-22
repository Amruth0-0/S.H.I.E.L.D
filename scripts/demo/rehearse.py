#!/usr/bin/env python3
"""Offline rehearsal for the live demo: does each line get the action the script promises?

Replays ``caller_reel.wav``, ``presenter_lines.wav`` if recorded, and every built
scenario reel (``scenario_<name>.wav``; ``--scenario NAME`` checks only that one) through the
real live path (``evaluation.live_eval.run_clip``: 250 ms frames → chunker → VAD →
SER → ASR → toxicity → decision), one session per file, the way
``POST /sessions/{id}/analyze`` does. Each decision is matched to the cue whose
line it falls in; a line's action is its most severe decision (``allow`` when
there is none). Prints line → expected → actual, and a swap for each failure.

Run it through the launcher, which sets the demo profile for this process only:

    scripts/shield.sh rehearse
    scripts/shield.sh rehearse gaming      # one scenario reel only

Exit code: 0 every line passed, 1 a line failed, 2 nothing to rehearse or the
pipeline did not load.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import os
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_caller_reel as reel  # noqa: E402

# Same order as evaluation.live_eval.most_severe (kept here so this module and
# its tests import without the backend).
SEVERITY = ("allow", "warn", "flag_for_review", "mask", "mute")
BUFFER_MS = 3000.0  # the shell's default delay buffer (D19)


@dataclass
class LineResult:
    cue: reel.Cue
    actions: list[str] = field(default_factory=list)
    transcripts: list[str] = field(default_factory=list)
    toxicity: list[str] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)

    @property
    def action(self) -> str:
        return max(self.actions or ["allow"], key=SEVERITY.index)

    @property
    def passed(self) -> bool:
        return self.action in self.cue.expected_actions

    @property
    def emotion(self) -> str:
        if not self.scores:
            return "-"
        totals: dict[str, float] = {}
        for s in self.scores:
            for k, v in s.items():
                totals[k] = totals.get(k, 0.0) + float(v)
        return max(totals, key=totals.get)

    @property
    def transcript(self) -> str:
        return " ".join(t for t in self.transcripts if t)

    @property
    def max_latency_ms(self) -> Optional[float]:
        return max(self.latencies_ms) if self.latencies_ms else None


def _get(chunk, name):
    return chunk.get(name) if isinstance(chunk, dict) else getattr(chunk, name, None)


def attribute(cues: Sequence[reel.Cue], chunks: Iterable) -> list[LineResult]:
    """Match chunk results (``live_eval.ChunkResult`` or dicts) to cue lines.

    A chunk belongs to the last cue that starts at or before it (0.5 s of slack:
    a 500 ms chunk can begin just before the line). Decisions are stamped on the
    last speech chunk of their window, so they fall inside or just after the line.
    """
    results = [LineResult(c) for c in cues]
    for chunk in chunks:
        t = (_get(chunk, "start_ms") or 0.0) / 1000.0
        owner = None
        for r in results:
            if r.cue.start_s <= t + 0.5:
                owner = r
        if owner is None:
            continue
        if _get(chunk, "speech") and _get(chunk, "scores"):
            owner.scores.append(_get(chunk, "scores"))
        action = _get(chunk, "action")
        if action is None:
            continue
        owner.actions.append(action)
        owner.transcripts.append(_get(chunk, "transcript") or "")
        if _get(chunk, "toxicity_label"):
            owner.toxicity.append(f"{_get(chunk, 'toxicity_label')} {(_get(chunk, 'toxicity_confidence') or 0):.2f}")
        if _get(chunk, "total_ms") is not None:
            owner.latencies_ms.append(float(_get(chunk, "total_ms")))
    return results


def suggestion(result: LineResult, used: Sequence[str], scenario: Optional[str] = None) -> str:
    """One line of advice for a failed line (``scenario``: the scenario reel it came from)."""
    cue = result.cue
    if result.action == "flag_for_review" and not result.transcript:
        return ("Whisper timed out (the pipeline falls back to flag_for_review): the CPU was busy, "
                "not a bad clip. Close heavy apps / other jobs and rerun")
    if scenario:
        return (f"replace {cue.source} in build_caller_reel.SCENARIOS['{scenario}'] with a clip that "
                f"got '{cue.expected}' ({reel.SCENARIO_SOURCE}), then scripts/shield.sh build-reel; "
                "on stage, say that this line came out differently and move on")
    if cue.source.endswith(".wav") and cue.label.startswith("caller"):
        family = "mute" if "mute" in cue.expected_actions else "warn"
        spare = [a for a in reel.ALTERNATES.get(family, ()) if a not in used]
        if spare:
            names = [spare[0] if n == cue.source else n for n in used]
            return ("swap the clip: python3 scripts/demo/build_caller_reel.py "
                    + " ".join(f"--use {n}" for n in names))
        return "no spare clip left; drop this line from the reel or show it on the Upload page"
    if not result.transcript and "allow" not in cue.expected_actions:
        return ("nothing was transcribed: speak closer, raise the mic (--gain 190), check the "
                "Input level bar, then re-record with scripts/shield.sh record")
    if "allow" in cue.expected_actions:
        return ("a calm line was flagged: re-record it more relaxed; if the toxicity column is "
                "not safe, say the line exactly as written")
    return (f"heard \"{result.transcript}\" but did not act: say the line exactly and clearly; "
            "check the demo profile is on (asr_fallback=always, toxic_mask_ignores_emotion=true)")


def print_table(title: str, results: Sequence[LineResult]) -> None:
    print(f"\n{title}")
    print(f"  {'#':>2}  {'line':<44} {'expected':<10} {'actual':<16} {'emotion':<9} {'toxicity':<15} {'late ms':>7}  result")
    for i, r in enumerate(results, start=1):
        text = (r.cue.text or r.cue.source)[:44]
        lat = r.max_latency_ms
        late = f"{lat:7.0f}" if lat is not None else "      -"
        flag = "PASS" if r.passed else "FAIL"
        if lat is not None and lat > BUFFER_MS:
            flag += " (late: decision after the 3 s buffer)"
        tox = r.toxicity[-1] if r.toxicity else "-"
        print(f"  {i:>2}  {text:<44} {r.cue.expected:<10} {r.action:<16} {r.emotion:<9} {tox:<15} {late}  {flag}")
        if r.transcript:
            print(f"      heard: \"{r.transcript}\"")


async def rehearse_file(pipeline, wav: Path) -> list[LineResult]:
    from evaluation.live_eval import run_clip  # noqa: PLC0415

    cues = reel.read_cues(reel.cues_path(wav))
    samples = reel.read_wav(wav)
    pcm = array.array("h", (max(-32768, min(32767, int(round(s * 32767)))) for s in samples))
    if sys.byteorder == "big":
        pcm.byteswap()
    run = await run_clip(pipeline, pcm.tobytes(), f"rehearse_{uuid.uuid4().hex[:8]}")
    return attribute(cues, run.chunks)


def select_files(demo_dir: Path, scenarios: Optional[Sequence[str]] = None) -> list[tuple[str, Path, Optional[str]]]:
    """(title, wav, scenario name or None) for every built reel that has a cue sheet.

    With ``scenarios``, only those scenario reels; otherwise the caller reel, the
    presenter lines and every scenario reel in ``reel.SCENARIOS`` order.
    """
    files: list[tuple[str, Path, Optional[str]]] = []
    if not scenarios:
        files += [("Angry-caller reel (recorded, played into shield_in)", demo_dir / "caller_reel.wav", None),
                  ("Presenter lines (your voice, calm)", demo_dir / "presenter_lines.wav", None)]
    for name, (title, _) in reel.SCENARIOS.items():
        if not scenarios or name in scenarios:
            files.append((f"Scenario '{name}': {title}", reel.scenario_path(name, demo_dir), name))
    return [(t, f, s) for t, f, s in files if f.is_file() and reel.cues_path(f).is_file()]


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Rehearse the live demo offline through the real pipeline.")
    p.add_argument("--demo-dir", type=Path, default=reel.DEFAULT_OUT_DIR,
                   help="Folder with caller_reel.wav / presenter_lines.wav / scenario_*.wav and their cue sheets.")
    p.add_argument("--scenario", action="append", metavar="NAME",
                   help="Check only this scenario reel (repeat). Default: everything that is built.")
    args = p.parse_args(argv)

    files = select_files(args.demo_dir, args.scenario)
    if args.scenario:
        missing = [n for n in args.scenario if not any(s == n for _, _, s in files)]
        if missing:
            print(f"No scenario reel {', '.join(missing)} in {args.demo_dir}: run scripts/shield.sh build-reel "
                  f"(scenarios: {', '.join(reel.SCENARIOS)}).")
            return 2
    else:
        if not any(f.name == "caller_reel.wav" for _, f, _ in files):
            print(f"No caller reel in {args.demo_dir}: run scripts/shield.sh build-reel first.")
            return 2
        if not any(f.name == "presenter_lines.wav" for _, f, _ in files):
            print("No presenter_lines.wav yet: record it once with scripts/shield.sh record "
                  "(the reels are checked without it for now).")

    os.environ.setdefault("PIPELINE_MODE", "real")
    from pipeline.factory import build_runtime_from_settings  # noqa: PLC0415

    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    print(f"Loading models… (1-min load {load:.1f} on {os.cpu_count()} CPUs)")
    if load > (os.cpu_count() or 1):
        print("warning: the machine is busy; Whisper may time out and lines show flag_for_review.")
    runtime = build_runtime_from_settings()
    if not runtime.ready:
        print(f"Pipeline not ready: {runtime.failure_summary()}")
        return 2
    cfg = runtime.config
    print(f"Engine: asr_fallback={cfg.get('asr_fallback')}, "
          f"toxic_mask_ignores_emotion={cfg.get('toxic_mask_ignores_emotion')}, vad={cfg.get('vad_engine')}")
    if cfg.get("asr_fallback") != "always" or cfg.get("toxic_mask_ignores_emotion") is not True:
        print("warning: the demo profile is not active; run this through scripts/shield.sh rehearse.")

    failed = 0
    try:
        for title, wav, scenario in files:
            results = asyncio.run(rehearse_file(runtime.pipeline, wav))
            print_table(title, results)
            used = [r.cue.source for r in results]
            for i, r in enumerate(results, start=1):
                if not r.passed:
                    failed += 1
                    print(f"  → line {i}: {suggestion(r, used, scenario)}")
    finally:
        if runtime.executor is not None:
            runtime.executor.shutdown(wait=False)

    print(f"\n{'All lines passed.' if not failed else f'{failed} line(s) failed.'} "
          "Timing on stage also depends on load: close heavy apps before the demo.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
