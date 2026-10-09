"""Fetch a sample of MuTox English test segments as 16 kHz mono WAV clips.

Only the needed byte range of each source MP3 is downloaded (segment +/- a
margin), located from the MP3 frame header (CBR) or the Xing TOC (VBR).

From the repo root (needs mutox.tsv from
https://dl.fbaipublicfiles.com/seamless/datasets/mutox.tsv in --dir)::

    backend/venv/bin/python shield_models/live_eval/fetch_mutox.py --per-class 150 --seed 2026

Each kept clip is verified: Whisper word timings locate MuTox's transcript in
the fetched window (similarity >= MIN_MATCH) and the clip is cut to it.
Writes <dir>/clips/, <dir>/selected.csv and <dir>/fetch_log.csv.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import struct
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

HERE = Path("datasets/raw/sources/mutox")  # overridden by --dir
MARGIN_S = 4.0
MIN_MATCH = 0.75
SR = 16_000
UA = "SHIELD-research-eval/1.0 (student project; fetches MuTox dataset segments)"

BITRATES = {  # (version_bits, layer_bits) -> table (kbps), index 1..14
    (3, 1): [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],      # MPEG1 L3
    (2, 1): [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],          # MPEG2 L3
    (0, 1): [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],          # MPEG2.5 L3
}
SAMPLE_RATES = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def id3_size(head: bytes) -> int:
    if head[:3] != b"ID3":
        return 0
    s = head[6:10]
    return 10 + ((s[0] & 0x7F) << 21 | (s[1] & 0x7F) << 14 | (s[2] & 0x7F) << 7 | (s[3] & 0x7F))


def parse_first_frame(buf: bytes, start: int):
    """Return (frame_offset, bitrate_bps, sample_rate, samples_per_frame, xing) or None."""
    for i in range(start, len(buf) - 4):
        if buf[i] != 0xFF or (buf[i + 1] & 0xE0) != 0xE0:
            continue
        b1, b2, b3 = buf[i + 1], buf[i + 2], buf[i + 3]
        ver, layer = (b1 >> 3) & 3, (b1 >> 1) & 3
        br_idx, sr_idx = (b2 >> 4) & 0xF, (b2 >> 2) & 3
        if ver == 1 or layer != 1 or br_idx in (0, 15) or sr_idx == 3:
            continue
        bitrate = BITRATES[(ver, layer)][br_idx - 1] * 1000
        sr = SAMPLE_RATES[ver][sr_idx]
        spf = 1152 if ver == 3 else 576
        mono = ((b3 >> 6) & 3) == 3
        side = (17 if mono else 32) if ver == 3 else (9 if mono else 17)
        x = i + 4 + side
        xing = None
        if buf[x:x + 4] in (b"Xing", b"Info"):
            flags = struct.unpack(">I", buf[x + 4:x + 8])[0]
            p = x + 8
            frames = nbytes = None
            if flags & 1:
                frames = struct.unpack(">I", buf[p:p + 4])[0]; p += 4
            if flags & 2:
                nbytes = struct.unpack(">I", buf[p:p + 4])[0]; p += 4
            toc = list(buf[p:p + 100]) if flags & 4 else None
            xing = (frames, nbytes, toc)
        return i, bitrate, sr, spf, xing
    return None


def frame_length(b1: int, b2: int) -> int:
    ver = (b1 >> 3) & 3
    bitrate = BITRATES[(ver, 1)][((b2 >> 4) & 0xF) - 1] * 1000
    sr = SAMPLE_RATES[ver][(b2 >> 2) & 3]
    pad = (b2 >> 1) & 1
    return (144 if ver == 3 else 72) * bitrate // sr + pad


def sync_offset(buf: bytes) -> int:
    """First offset where two consecutive valid MPEG L3 frame headers start."""
    i = 0
    while True:
        fr = parse_first_frame(buf, i)
        if fr is None:
            return -1
        j = fr[0]
        try:
            n = frame_length(buf[j + 1], buf[j + 2])
            nxt = parse_first_frame(buf[j + n:j + n + 4] + b"\0\0\0\0", 0)
            if nxt is not None and nxt[0] == 0:
                return j
        except (KeyError, IndexError, ZeroDivisionError):
            pass
        i = j + 1


def byte_offset(t_s: float, audio_start: int, bitrate: int, sr: int, spf: int, xing, total_len: int) -> int:
    if xing and xing[0] and xing[2]:
        frames, nbytes, toc = xing
        duration = frames * spf / sr
        nbytes = nbytes or (total_len - audio_start)
        pct = max(0.0, min(99.999, 100.0 * t_s / duration))
        i = int(pct)
        a = toc[i]
        b = toc[i + 1] if i < 99 else 256
        frac = a + (b - a) * (pct - i)
        return audio_start + int(frac / 256.0 * nbytes)
    return audio_start + int(t_s * bitrate / 8)


def fetch_segment(client: httpx.Client, url: str, start_ms: int, end_ms: int) -> np.ndarray:
    head = client.get(url, headers={"Range": "bytes=0-131071"})
    if head.status_code != 206:
        raise RuntimeError(f"no range support (HTTP {head.status_code})")
    total = int(head.headers.get("content-range", "*/0").split("/")[-1] or 0)
    buf = head.content
    a0 = id3_size(buf)
    if a0 >= len(buf) - 1024:  # very large ID3 tag (cover art): fetch past it
        buf = client.get(url, headers={"Range": f"bytes={a0}-{a0 + 65535}"}).content
        frame = parse_first_frame(buf, 0)
        if frame:
            frame = (frame[0] + a0, *frame[1:])
    else:
        frame = parse_first_frame(buf, a0)
    if not frame:
        raise RuntimeError("no MP3 frame header")
    off, bitrate, sr, spf, xing = frame
    t0 = max(0.0, start_ms / 1000 - MARGIN_S)
    t1 = end_ms / 1000 + MARGIN_S
    b0 = byte_offset(t0, off, bitrate, sr, spf, xing, total)
    b1 = byte_offset(t1, off, bitrate, sr, spf, xing, total) + 4096
    r = client.get(url, headers={"Range": f"bytes={b0}-{b1}"})
    if r.status_code != 206:
        raise RuntimeError(f"range fetch failed (HTTP {r.status_code})")
    sync = sync_offset(r.content)
    if sync < 0:
        raise RuntimeError("no MP3 frame sync in fetched range")
    audio, file_sr = sf.read(io.BytesIO(r.content[sync:]), dtype="float32", always_2d=True)
    # Decoding starts `sync` bytes after b0: shift the window accordingly.
    t0 += sync * 8 / bitrate if not (xing and xing[0]) else sync / max(1, (b1 - b0)) * (t1 - t0)
    audio = audio.mean(axis=1)
    if file_sr != SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=SR)
    if len(audio) < 1.0 * SR:
        raise RuntimeError("decoded window too short")
    return audio  # the whole +/- MARGIN_S window; align() cuts the sentence


def _norm(text: str) -> list[str]:
    import re
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def align(model, window: np.ndarray, transcript: str):
    """Find the transcript in the window via Whisper word timings.

    Returns (clip, match_ratio, whisper_text); clip is None if no match.
    """
    import difflib
    res = model.transcribe(window, fp16=False, language="en", temperature=0.0,
                           condition_on_previous_text=False, word_timestamps=True)
    words = [(w["word"], w["start"], w["end"]) for sg in res["segments"] for w in sg["words"]]
    ref = _norm(transcript)
    toks = [(_norm(w) or [""])[0] for w, _, _ in words]
    best = (0.0, 0, 0)
    for i in range(len(toks)):
        for L in (len(ref) - 1, len(ref), len(ref) + 1):
            if L <= 0:
                continue
            r = difflib.SequenceMatcher(None, ref, toks[i:i + L]).ratio()
            if r > best[0]:
                best = (r, i, min(len(words), i + L) - 1)
    ratio, i, j = best
    if not words or ratio < MIN_MATCH:
        return None, ratio, res.get("text", "").strip()
    t0 = max(0.0, words[i][1] - 0.15)
    t1 = min(len(window) / SR, words[j][2] + 0.25)
    clip = window[int(t0 * SR):int(t1 * SR)]
    text = "".join(w for w, _, _ in words[i:j + 1]).strip()
    return clip, ratio, text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-attempts", type=int, default=600, help="per class")
    ap.add_argument("--dir", type=Path, default=HERE, help="folder with mutox.tsv; output goes here")
    args = ap.parse_args()
    globals()["HERE"] = args.dir

    import whisper
    model = whisper.load_model("tiny", device="cpu")

    rows = []
    with open(HERE / "mutox.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["lang"] == "eng" and r["partition"] == "devtest" and r["label"] in ("0", "1"):
                rows.append(r)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    out_dir = HERE / "clips"
    out_dir.mkdir(exist_ok=True)
    log, kept = [], []
    downloaded_bytes = 0

    def download(r):
        url, s, e = r["public_url_segment"].rsplit(" ", 2)
        try:
            with httpx.Client(follow_redirects=True, timeout=15, headers={"User-Agent": UA}) as c:
                return r, fetch_segment(c, url, int(s), int(e)), ""
        except Exception as exc:  # noqa: BLE001
            return r, None, f"{type(exc).__name__}: {exc}"[:200]

    for label in ("1", "0"):
        cands = [r for r in rows if r["label"] == label][: args.max_attempts]
        got = attempted = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i in range(0, len(cands), 16):
                if got >= args.per_class:
                    break
                for fut in as_completed([pool.submit(download, r) for r in cands[i:i + 16]]):
                    r, window, err = fut.result()
                    attempted += 1
                    entry = {"id": r["id"], "label": label, "status": "fetch_failed", "error": err,
                             "match": "", "whisper_text": ""}
                    if window is not None:
                        downloaded_bytes += int(len(window) / SR * 16000)  # ~128 kbps estimate
                        if got >= args.per_class:
                            entry["status"] = "surplus"
                        else:
                            clip, ratio, text = align(model, window, r["audio_file_transcript"])
                            entry.update(match=f"{ratio:.2f}", whisper_text=text)
                            if clip is None:
                                entry["status"] = "no_match"
                            else:
                                url, s, e = r["public_url_segment"].rsplit(" ", 2)
                                name = f"mutox_{r['id']}.wav"
                                sf.write(out_dir / name, clip, SR, subtype="PCM_16")
                                entry["status"] = "ok"
                                got += 1
                                kept.append({
                                    "file": name, "id": r["id"], "label": label,
                                    "transcript": r["audio_file_transcript"],
                                    "toxicity_types": r["toxicity_types"],
                                    "url": url, "start_ms": s, "end_ms": e,
                                    "match": f"{ratio:.2f}", "clip_s": f"{len(clip) / SR:.2f}",
                                })
                    log.append(entry)
        print(f"label {label}: {got} verified clips from {attempted} attempts", flush=True)

    with open(HERE / "fetch_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label", "status", "error", "match", "whisper_text"])
        w.writeheader(); w.writerows(log)
    with open(HERE / "selected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]))
        w.writeheader(); w.writerows(kept)
    print(f"approx. downloaded: {downloaded_bytes / 1e6:.0f} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
