# Demo-Day Checklist

One page for the final demonstration. The full script and viva answers are in
[demo-script.md](demo-script.md); setup details are in [user-manual.md](user-manual.md).

Run everything from the **main checkout** (`~/DevSpace/Major proj/S.H.I.E.L.D`).
It has the real model weights; a fresh worktree or clone only has Git LFS pointers
until `git lfs pull`.

---

## The evening before

- [ ] `git checkout main && git pull`, then `git log -1` shows the commit you rehearsed.
- [ ] Tag it so you can roll back: `git tag v1.0-demo && git push origin v1.0-demo`.
- [ ] `scripts/shield.sh rehearse`: every reel line must print **PASS** (3 warn, 1 mute).
- [ ] `scripts/shield.sh record` once (your 3 calm lines). This gives the Upload backup
      a `presenter_lines.wav`.
- [ ] Record the backup video from a rehearsal that passed (screen and system audio).
- [ ] Laptop charged, charger packed, AB13X headset packed.

## 15 minutes before

1. Close heavy apps (browsers with many tabs, IDE indexing, training jobs).
2. Plug in the AB13X headset. **Check that its inline mute switch is off.**
3. Start everything:
   ```bash
   cd ~/DevSpace/Major\ proj/S.H.I.E.L.D
   scripts/shield.sh solo --demo --gain 190
   ```
   Check for the **DEMO PROFILE ON** banner (ASR fallback always, toxic mask ignores
   emotion, transcribe all). There is no `shield.sh demo` subcommand; it is `solo --demo`.
4. In the app: **sign in** with a real account (not *Try the demo*), open **Live Console**,
   press **Start**. The status line must read **PROTECTED**.
5. In a second terminal, run `scripts/shield.sh status`. It must show `demo profile ON`,
   all three models loaded, and one mic loopback.
6. Say a test line. The **Input level** bar must pass the amber mark, and the line must
   appear in **Live transcript** with 🙂.
7. Play the reel once at low speaker volume: `scripts/shield.sh play-caller`.

## What the audience must see

| Step | Expected on screen |
|------|--------------------|
| Calm line, live | Line in **Live transcript**, 🙂 non-aggressive, allowed, plays 3 s later |
| Calm insult, live ("You are a useless idiot.") | Beep; transcript shown, toxicity *toxic*, action **mask** |
| `play-caller`, lines 1–3 (acted angry) | 😡 aggressive, action **warn**, audio still plays |
| `play-caller`, line 4 (MuTox, profanity) | 😡, *toxic*, action **mute**, silence |
| **Live Dashboard** | Emotion chart with two dot types (aggressive / non-aggressive) |

Say openly that the angry lines are recordings (CREMA-D actors, one MuTox clip).

Longer runs: `scripts/shield.sh play-caller finale` (or `rollercoaster`, `escalation`, `moodswings`,
`emotions`, `realworld`), 16 recorded lines each, and spoken scripts; all in
[demo-scenarios.md](demo-scenarios.md). Check them the evening before with `scripts/shield.sh rehearse`.

## If something fails

| Problem | Do this |
|---------|---------|
| Input bar flat or below amber | Check the inline mute switch; re-run with a higher `--gain`; speak closer |
| No session, *NO SESSION* or *BACKEND OFFLINE* | Press **Retry**; else `scripts/shield.sh stop` and start again |
| Stop/Start pressed in the app | Re-route the capture: `scripts/setup_virtual_sink.sh listen` |
| Echo or feedback | Speaker down or away from the mic; headset for you |
| *MODELS NOT LOADED* | `scripts/shield.sh status` names the stage; play the backup video and show `/health` |
| Mic or routing fails | **Upload** page: `datasets/raw/demo/caller_reel.wav`, then `presenter_lines.wav` |
| Reel line gives the wrong action | Say so plainly (emotion recognition is weak beyond acted speech) and move on |
| Insult heard before the beep | Explain the 3 s buffer trade-off (D8/D19); not a bug |
| Nothing works | Login page → **Try the demo** (scripted, no backend), then the backup video |

## Roll back to the rehearsed version

```bash
scripts/shield.sh stop
git stash push -u -m demo-rollback   # only if there are local changes
git checkout v1.0-demo
git lfs pull                         # only if model files changed since the tag
scripts/shield.sh solo --demo --gain 190
```

Go back afterwards with `git checkout main`.

## After the demo

- [ ] Ctrl+C in the launcher terminal (or `scripts/shield.sh stop`). This restores the mic
      gain and removes the virtual devices.
