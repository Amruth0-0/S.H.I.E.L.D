"""Fetch the CREMA-D subset used by the public live test set.

Picks 50 of the 91 actors and one clip per emotion each (NEU, ANG, FEA, SAD,
HAP, DIS; intensity XX or HI preferred) with a fixed seed, and downloads only
those WAVs (~25 MB) from the CREMA-D GitHub repository (ODbL).

From the repo root::

    backend/venv/bin/python shield_models/live_eval/fetch_cremad.py
"""

from __future__ import annotations

import argparse
import collections
import random
import subprocess
import sys
from pathlib import Path

import httpx

REPO = "CheyneyComputerScience/CREMA-D"
MEDIA = f"https://media.githubusercontent.com/media/{REPO}/master/AudioWAV/"
EMOTIONS = ("NEU", "ANG", "FEA", "SAD", "HAP", "DIS")


def list_files() -> list[str]:
    out = subprocess.run(
        ["gh", "api", f"repos/{REPO}/git/trees/master?recursive=1",
         "--jq", '.tree[] | select(.path|startswith("AudioWAV/")) | .path'],
        check=True, capture_output=True, text=True,
    ).stdout
    return [line.split("/", 1)[1] for line in out.splitlines() if line.endswith(".wav")]


def select(files: list[str], actors: int, seed: int) -> list[str]:
    by = collections.defaultdict(list)
    for f in files:
        actor, _, emo, _ = f[:-4].split("_")
        by[(actor, emo)].append(f)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(sorted({a for a, _ in by}), actors))
    picked = []
    for actor in chosen:
        for emo in EMOTIONS:
            cands = [f for f in by[(actor, emo)] if f.split("_")[3][:2] in ("XX", "HI")] or by[(actor, emo)]
            picked.append(rng.choice(cands))
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("datasets/raw/sources/cremad"))
    ap.add_argument("--actors", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    wav_dir = args.dir / "AudioWAV"
    wav_dir.mkdir(parents=True, exist_ok=True)
    picked = select(list_files(), args.actors, args.seed)
    (args.dir / "selected.txt").write_text("\n".join(picked) + "\n")
    failed = 0
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        for name in picked:
            dest = wav_dir / name
            if dest.exists() and dest.stat().st_size > 0:
                continue
            r = client.get(MEDIA + name)
            if r.status_code != 200 or r.content[:4] != b"RIFF":
                failed += 1
                print(f"failed: {name} (HTTP {r.status_code})")
                continue
            dest.write_bytes(r.content)
    print(f"{len(picked) - failed}/{len(picked)} clips in {wav_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
