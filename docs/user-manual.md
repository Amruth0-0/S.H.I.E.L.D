# S.H.I.E.L.D. User Manual

S.H.I.E.L.D. listens to a live audio stream, holds it for 3 seconds, and plays it
on with harmful speech beeped out or silenced. This manual covers installing,
running and using the desktop app. Developers should start from `README.md` and
`AGENTS.md` instead.

---

## 1. What it does

1. The desktop app captures your microphone or system audio in 250 ms frames and
   keeps them in a **3-second delay buffer**.
2. The backend checks each half-second of speech for an angry, disgusted or fearful
   tone (speech emotion recognition).
3. When the tone is aggressive, it transcribes the whole utterance with Whisper and
   scores the transcript for toxicity. Calm utterances are transcribed too, but only
   when no other transcription is waiting, unless **live transcript mode** is on
   (see *Live transcript*, below), which transcribes every utterance.
4. The decision engine picks one action per utterance:

| Action | What you hear | When |
|--------|---------------|------|
| allow | the original audio | calm speech, or nothing harmful found |
| warn | the original audio; an alert on the dashboard | aggressive tone, harmless words, or mild toxicity |
| mask | a beep over the flagged audio | offensive words, or toxic words with a moderate score |
| mute | silence over the flagged audio | clearly toxic words in an aggressive tone |

Audio that has already left the 3-second buffer when a decision arrives cannot be
changed (see *Known limits*).

---

## 2. Install

Follow [Getting Started (clean checkout)](../README.md#getting-started-clean-checkout). In short:

1. Install Python 3.12, Node.js 20.19+, Rust with the Tauri prerequisites, and Git LFS.
   Then clone the repository and run `git lfs pull` for the model weights (~540 MB).
2. Create the backend virtualenv and install its requirements.
3. Run `scripts/fetch_models.sh` once with internet. After that the app works offline.
4. Copy `backend/.env.example` to `backend/.env` and set `JWT_SECRET_KEY` and
   `AUTH_SECRET_TOKEN`; the server refuses the built-in defaults.

---

## 3. Start

On Linux, one command starts everything and undoes it afterwards:

```bash
scripts/shield.sh solo --gain 190   # backend + desktop app
scripts/shield.sh call --gain 190   # the same, plus audio routing for a live call (section 4)
```

It checks the setup first and prints a fix for anything missing. Then it starts the
backend offline, waits until the models are loaded, and opens the app. Leave it
running. **Ctrl+C** in its terminal, or `scripts/shield.sh stop`, stops everything it
started and puts the mic volume back. `scripts/shield.sh status` shows the
backend's health and which models are loaded. Leave out `--gain` if your mic is
loud enough. All options are in `scripts/README.md`.

On Windows, the same from PowerShell (section 4 has the VB-Cable steps):

```powershell
.\scripts\shield.ps1 solo
.\scripts\shield.ps1 call
```

It runs the same checks, starts the backend and the app, and stops them on **Ctrl+C**
or `.\scripts\shield.ps1 stop`. Mic volume is set in Windows Settings → System → Sound
→ Input; then use **Calibrate microphone** in the app's Settings → Audio Capture.

By hand (also the way on macOS):

```bash
cd backend && HF_HUB_OFFLINE=1 venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
cd frontend && cp .env.example .env && npm ci && npm run tauri:dev
```

Register an account and sign in, then open **Settings**. The *Backend health* card should show all three models
(SER, ASR, toxicity) as loaded and not mock. If one shows an error, check the
backend terminal.

---

## 4. Route the audio

Decide whose speech should be moderated:

- **Your own voice** (what the other side of a call hears): capture your
  microphone, send the intercepted output to a virtual device, and choose that
  device as the call app's microphone.
- **Incoming audio** (what you hear): capture the call app's output and play the
  intercepted audio on your speakers.

See [Live Demo Audio Routing](../README.md#live-demo-audio-routing) for a quick reference.

| OS | Virtual device |
|----|----------------|
| Linux | `scripts/shield.sh call` sets up the outgoing call route. For manual routing, create the virtual devices with `scripts/setup_virtual_sink.sh up` first. |
| Windows | VB-Cable; `.\scripts\shield.ps1 call` checks it is installed and prints what to select |
| macOS | BlackHole, used the same way |

**Linux, a live call with your own voice moderated:**

1. Run `scripts/shield.sh call --gain 190`.
2. Sign in, open the **Live Console** and press **Start**. The launcher then routes the
   censored audio to the virtual microphone and plays it on your earphones as well,
   about 3 s late.
3. In Meet or Discord, choose **SHIELD_mic** as the microphone.
4. If you press Stop and then Start again, run `scripts/setup_virtual_sink.sh speak`.
5. Use `--monitor <sink>` to hear the audio on a device other than your default output.

**Linux, manual audio routing:** Install `pulseaudio-utils` or the equivalent
package that provides `pactl`, `parec`, and `pacat`. Run
`scripts/setup_virtual_sink.sh up` before starting capture.

- For incoming audio, select **System Audio** in S.H.I.E.L.D. and route the call
  app's output to **SHIELD_in**. Leave **Intercepted Audio Output** on the
  default speakers or headphones.
- For outgoing audio, keep **Microphone** as the source and select **shield_out**
  under **Intercepted Audio Output**. In the call app, choose **SHIELD_mic**.

**Windows, a live call with your own voice moderated:**

1. Install [VB-Cable](https://vb-audio.com/Cable/) once (as administrator, then reboot).
2. Run `.\scripts\shield.ps1 call`. It stops with the download link if VB-Cable is missing.
3. Sign in, open **Settings** → *Intercepted Audio Output* and choose **CABLE Input**.
   Keep Audio Capture on your real microphone. Open the **Live Console** and press **Start**.
4. In Meet or Discord, choose **CABLE Output** as the microphone.
5. To hear the censored copy yourself, run `control mmsys.cpl,,1`. Open
   Recording → CABLE Output → Properties → Listen, tick *Listen to this device*
   and choose your earphones. Untick it after the call.

If the app reports that a virtual driver is missing, install the device above and
restart the app.

---

## 5. Use the app

| Page | Use it to |
|------|-----------|
| **Live Console** (`/console`) | Start or stop capture; the status line says whether speech is really being moderated, the input meter whether the mic is loud enough. **Live transcript** shows what was said, **Decisions** what was acted on. **Clear** empties the on-screen feed; saved sessions stay in History |
| **Live Dashboard** (`/dashboard`) | Emotion and toxicity charts, event details, export |
| **Upload** (`/upload`) | Analyse a recorded file (≤ 25 MB, ≤ 120 s) through the same pipeline |
| **History** (`/history`) | Past sessions; open one for its decisions and transcripts (`/sessions` links redirect here) |
| **Analytics** (`/analytics`) | Emotion and toxicity trends across sessions |
| **Review** (`/review`) | Check what the system did. **Needs review** lists masked, muted and flagged decisions from your recent sessions; mark each **Correct** or **False positive** (it should have been allowed), with an optional note. **All unreviewed** adds allowed decisions, which you can mark **False negative** and say what should have happened. Moderators and admins also see the false-positive / false-negative rates over every review and the dialect bias report. Admins see everyone's sessions; moderators and users see their own |
| **Settings** (`/settings`) | Backend health, delay length, output device |

**Status line** (top of the Live Console): **PROTECTED** only when the backend is
up, its models are loaded, a session exists, capture is running and the
connection is live. Otherwise it names what is missing, e.g. *NOT PROTECTED —
BACKEND OFFLINE*, *MODELS NOT LOADED*, *NO SESSION*, *RECONNECTING…*, with a
**Retry** button when the connection was lost. Capture never starts if the
session could not be created.

**Live transcript** (Live Console, first tab): one line per utterance, newest at
the bottom, with the time it was decided. Clean lines are grey; warned, masked
and muted lines are coloured and carry their action. The feed follows new lines
unless you scroll up. By default calm sentences are transcribed only while the
backend is not busy, so some may be missing (the tab says so). To see every
utterance, add this line to `backend/.env` and restart the backend:

```text
PIPELINE_TRANSCRIBE_ALL=true
```

Settings shows *Live transcript (every utterance) on* when it is active. It costs
more CPU: one Whisper call per utterance instead of only for aggressive ones.

**Delay** (Settings): 3 s is the default. A longer delay gives decisions more
time to arrive but makes conversation feel slower. If you saved a delay in Settings
before the default changed (it was 2 s), your saved value is kept; set it to 3 s
by hand to use the new default.

---

## 6. Privacy

- Transcripts of flagged utterances are stored in the local database so you can
  review them. Nothing is sent to any server other than your own backend.
- Clean lines in the live transcript are shown on screen only; they are not
  stored, and **Clear** or signing out removes them. Set
  `PERSIST_CLEAN_TRANSCRIPTS=true` in `backend/.env` to store them in History too.
- Transcript text is not written to the logs, and the backend log shows the
  sign-in token in WebSocket addresses as `token=***`.
- Set `TRANSCRIPT_RETENTION_DAYS` in `backend/.env` to blank stored transcripts
  after that many days.
- Deleting a session deletes its transcripts.

---

## 7. Known limits

- **Calm insults often pass.** Calm speech is transcribed only when the computer is
  not busy with other speech, and the toxicity model misses most natural insults.
- **Long phrases are only partly muted.** Only the part of a phrase still inside
  the 3-second buffer can be muted. `PIPELINE_PARTIAL_ASR=triggered` in
  `backend/.env` decides while a phrase is still being spoken. It is off by
  default: on a busy laptop it delayed other decisions and costs much more CPU
  (see D23). Try it only on a fast, otherwise idle computer.
- **English only.** Recognition is less accurate with heavy background noise or
  strong accents.
- **Measured accuracy is modest.** Emotion recognition is near chance on unseen
  actors, and toxicity F1 is about 0.5–0.7 on natural speech. Treat decisions as
  assistance, not proof.

Full measurements: `.superpowers/context/results-and-limitations.md`.

---

## 8. Troubleshooting

| Symptom | Fix |
|---------|-----|
| Settings shows a model as mock or with an error | Run `git lfs pull` and `scripts/fetch_models.sh`; restart the backend |
| Console says *CONNECTION LOST* | The backend stopped answering after about 1.5 min of retries; start it and press **Retry** |
| Backend will not start before a demo | On the login page, click **Try the demo**: a scripted conversation runs without backend, microphone or account |
| No decisions while speaking | Watch **Input level** on the Console: the bar must pass the amber mark (−36 dB, the backend's speech level). *Too quiet to detect speech* = raise the mic gain (the AB13X headset needs about 190 %: `pactl set-source-volume <source> 190%`) and check the headset's inline mute. Calm speech is allowed by design |
| `shield.sh` / `shield.ps1` stops at preflight | Each `[x]` line names the fix (venv, `git lfs pull`, secrets in `backend/.env`, `npm ci`, VB-Cable) |
| `shield.ps1` "cannot be loaded because running scripts is disabled" | Run `powershell -ExecutionPolicy Bypass -File scripts\shield.ps1 solo` |
| `shield.sh` says port 8000 is in use | Another program has the port: stop it or pass `--port <n>`. A S.H.I.E.L.D. backend already running there is reused |
| Call partner hears nothing | Run `scripts/shield.sh status`: the playback stream must be listed. Press Start in the app, then `scripts/setup_virtual_sink.sh speak` |
| Echo while testing | Do not capture system audio and play to the same speakers; use a virtual device |
| Only some sentences appear in the Live transcript | Calm speech is transcribed only while the backend is idle: set `PIPELINE_TRANSCRIBE_ALL=true` in `backend/.env` and restart. A very short reply ("ok") can still be dropped if Whisper is unsure of it |
| Upload rejected | Files must be ≤ 25 MB and ≤ 120 s, in WAV/FLAC/MP3 or raw 16 kHz PCM |
