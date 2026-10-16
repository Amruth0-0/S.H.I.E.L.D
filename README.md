# S.H.I.E.L.D.
### Smart Harmful Interaction Evaluation and Live Detection

> An AI-powered real-time voice moderation system for safer online communication.

---

## Overview
S.H.I.E.L.D. is an AI-powered voice moderation platform that detects harmful speech during live conversations.

The system follows a multi-stage moderation pipeline where incoming audio is first analyzed using **Speech Emotion Recognition (SER)**. Audio segments with high-risk emotions are then transcribed using **Whisper ASR** and evaluated by a **Toxicity Classification** model. A **Decision Engine** combines these predictions to determine the appropriate moderation action.

The project is currently under active development with a focus on building a modular, scalable, and low-latency architecture.
---

## Project Modules

- **Machine Learning** – Speech Emotion Recognition, Whisper ASR, Toxicity Classification, and model optimization.
- **Backend** – FastAPI APIs, WebSockets, audio streaming, session management, and moderation pipeline orchestration.
- **Frontend** – React dashboard for live audio streaming, moderation results, transcripts, and analytics.

---

## Tech Stack

### Machine Learning

- Python 3.12
- PyTorch
- Hugging Face Transformers
- faster-whisper (Whisper `tiny.en`, int8)
- Librosa
- NumPy
- Energy (RMS) voice activity detection

### Backend

- FastAPI
- WebSockets
- Python

### Frontend

- React 18
- TypeScript
- Vite
- Tailwind CSS

---

## Getting Started (clean checkout)

These steps take a fresh clone to a running system on one machine (Linux, macOS or
Windows/WSL). After step 2 nothing needs the internet.

### Prerequisites

| Tool | Version | Used for |
|------|---------|----------|
| Git + [Git LFS](https://git-lfs.com) | any recent | ONNX model weights (~540 MB) |
| Python | 3.12 | backend + ML models |
| Node.js + npm | 20 | React frontend |
| Rust (stable) + [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) | — | native desktop shell (audio capture) |

On Debian/Ubuntu the Tauri and audio libraries are:

```bash
sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libsoup-3.0-dev libasound2-dev libssl-dev pkg-config
```

### 1. Clone

```bash
git lfs install
git clone https://github.com/Amruth0-0/S.H.I.E.L.D.git
cd S.H.I.E.L.D
```

### 2. Backend environment

```bash
cd backend
python3.12 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu   # tests, notebooks (optional)
cd ..
```

`requirements.txt` is the pinned runtime set; `requirements-dev.txt` adds pytest,
training and notebook extras. The CPU index keeps torch small (no CUDA).

### 3. Models (one time, needs internet)

```bash
scripts/fetch_models.sh
```

This runs `git lfs pull` (SER + toxicity ONNX weights) and caches the Whisper `tiny`
weights and the DistilBERT tokenizer into `models_cache/` (git-ignored). The backend
loads them from there, so the demo runs offline. To guarantee that no Hugging Face
request is attempted, also set `HF_HUB_OFFLINE=1` when starting the backend. Use
`SHIELD_MODELS_CACHE_DIR` to put the cache elsewhere. If the cache is missing, the
backend falls back to downloading on first start.

### 4. Configure the backend

```bash
cp backend/.env.example backend/.env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste into JWT_SECRET_KEY
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste into AUTH_SECRET_TOKEN
```

The server refuses to start with the built-in default secrets unless `DEBUG=true`.
Every option is documented in [`backend/.env.example`](backend/.env.example);
privacy options (`LOG_TRANSCRIPTS`, `TRANSCRIPT_RETENTION_DAYS`) are explained in
[`backend/docs/retention_and_auth_policy.md`](backend/docs/retention_and_auth_policy.md).

### 5. Run the backend

```bash
cd backend
HF_HUB_OFFLINE=1 venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health`: `"ready": true` means SER, Whisper and the
toxicity model all loaded (each stage reports its error otherwise). API docs are at
`/docs`. `PIPELINE_MODE=mock` starts it with deterministic mock models instead.

### 6. Run the desktop app

```bash
cd frontend
cp .env.example .env        # points at http://localhost:8000
npm ci
npm run tauri:dev
```

Register an account in the app and sign in. (`npm run dev` serves the UI in a browser
at `http://localhost:5173` without native audio capture.) Roles are explained in the
retention and auth policy above.

### 7. Run the tests

```bash
# backend (from backend/)
PYTHONPATH=..:. venv/bin/python -m pytest -q
# ML package (from the repository root)
PYTHONPATH=. backend/venv/bin/python -m pytest shield_models/tests -q
# frontend (from frontend/)
npx tsc -b && npx vitest run
# native shell (from frontend/src-tauri/)
cargo test
```

Tests that need the real model weights skip themselves when they are missing;
`SHIELD_REAL_MODEL_TESTS=1` runs the fully real smoke test. CI
(`.github/workflows/ci.yml`) runs the same suites without the LFS weights.

---

## Live Demo Audio Routing

S.H.I.E.L.D. holds audio in a delay buffer (3 s by default) and plays a censored
copy. Route audio so that copy is what a person hears:

| Goal | Capture | Intercepted output | Call app setting |
|------|---------|--------------------|------------------|
| Censor what **you** hear | The call app's output | Your speakers | Output → virtual input device |
| Censor what the **other side** hears | Your microphone | Virtual output device | Microphone → that device's capture side |

**Linux (PipeWire / PulseAudio).** Start capture in the app, then:

```bash
scripts/setup_virtual_sink.sh up       # create shield_in, shield_out, shield_mic
scripts/setup_virtual_sink.sh speak    # censor your voice: call app mic = "SHIELD_mic"
scripts/setup_virtual_sink.sh listen   # censor incoming audio: call app output = "SHIELD_in"
scripts/setup_virtual_sink.sh down     # remove the virtual devices
```

The script only moves S.H.I.E.L.D.'s own streams; it never changes your default
speakers or microphone.

**Windows.** Install [VB-Cable](https://vb-audio.com/Cable/). To censor your voice,
choose **CABLE Input** in Settings → *Intercepted Audio Output* and select **CABLE
Output** as the call app's microphone.

**macOS.** Install [BlackHole](https://existential.audio/blackhole/) and use it the
same way as VB-Cable.

Without this routing, *system_audio* capture with playback to the same speakers
would echo, so the shell disables local playback in that case.

---

## AI-Assisted Development

This repository includes an AI knowledge base to help developers and AI coding assistants contribute consistently.

When using an AI coding assistant (Claude Code, Cursor, ChatGPT, Gemini, GitHub Copilot, Codex, etc.), start your prompt with:

```text
Read and follow AGENTS.md and SKILLS.md.

<your task here>
```

This ensures the AI follows the project's architecture, development workflow, and coding standards.

---

> 🚧 **Project Status:** Active Development
>
> The architecture, documentation, and implementation are continuously evolving as new features are added.