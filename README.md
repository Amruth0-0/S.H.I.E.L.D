# S.H.I.E.L.D.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/shield-banner.png">
    <img src="docs/assets/shield-banner.gif" alt="S.H.I.E.L.D. — Real-time voice moderation. A cyan waveform runs through a shield." width="1040">
  </picture>
</p>

**Smart Harmful Interaction Evaluation and Live Detection** is a desktop prototype for moderating live English voice chats. It listens to a microphone or routed call audio, analyzes both vocal tone and the words spoken, and can beep or silence flagged portions of a delayed audio stream. The live dashboard shows moderation decisions as they happen.

[Quickstart](#getting-started-clean-checkout) · [Audio routing](#live-demo-audio-routing) · [How it works](#how-it-works) · [Evaluation](#evaluation-and-limitations) · [Contributing](#contributing)

## What you can do

- **Moderate live audio.** Capture your microphone or route in a call's audio. Send the moderated stream to your headphones or a virtual microphone.
- **Inspect decisions.** Follow transcripts, warnings, and moderation events in the live console. Review session history and analytics after a run.
- **Run the models locally.** After downloading the model files, the backend can run offline. A deterministic mock mode is available for UI and API development.

## Getting Started (clean checkout)

Install **Git with Git LFS**, **Python 3.12**, and **Node.js 20.19+ with npm**. For desktop audio capture, also install **stable Rust** and the [Tauri system prerequisites](https://v2.tauri.app/start/prerequisites/). Allow room for the ONNX weights (about 540 MB) and the transcription model cache.

### 1. Clone and install

**Linux or macOS** (Bash or Zsh)

```bash
git lfs install
git clone https://github.com/Amruth0-0/S.H.I.E.L.D.git
cd S.H.I.E.L.D

python3.12 -m venv backend/venv
backend/venv/bin/python -m pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
scripts/fetch_models.sh
npm --prefix frontend ci
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

<details>
<summary>Windows setup (PowerShell)</summary>

```powershell
git lfs install
git clone https://github.com/Amruth0-0/S.H.I.E.L.D.git
Set-Location S.H.I.E.L.D

py -3.12 -m venv backend\venv
.\backend\venv\Scripts\python.exe -m pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
git lfs pull
.\backend\venv\Scripts\python.exe -m shield_models.model_cache
npm --prefix frontend ci
Copy-Item backend/.env.example backend/.env
Copy-Item frontend/.env.example frontend/.env
```

</details>

In `backend/.env`, replace `JWT_SECRET_KEY` and `AUTH_SECRET_TOKEN` with distinct secrets. Run `backend/venv/bin/python -c "import secrets; print(secrets.token_urlsafe(48))"` twice and paste one result into each setting. On Windows, use `.\backend\venv\Scripts\python.exe` in place of `backend/venv/bin/python`.

### 2. Launch the desktop app

From the repository root, run the launcher for your platform.

| Platform | Start a local microphone session |
| --- | --- |
| Linux | `scripts/shield.sh solo` |
| Windows | `.\scripts\shield.ps1 solo` |
| macOS | Start the backend and desktop app using the commands below |

<details>
<summary>Start the services manually</summary>

In one terminal from the repository root, start the API.

```bash
cd backend
HF_HUB_OFFLINE=1 venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On PowerShell, set `$env:HF_HUB_OFFLINE = '1'` and use `.\venv\Scripts\python.exe` after changing into `backend`.

In a second terminal from the repository root, start the desktop app.

```bash
npm --prefix frontend run tauri:dev
```

For browser-based UI development, run `npm --prefix frontend run dev`. The browser UI runs at [localhost:5173](http://localhost:5173). Native capture and buffered playback run in the desktop app. To skip the model downloads for UI or API development, set `PIPELINE_MODE=mock` in `backend/.env` and use this manual startup.

</details>

Register an account, sign in, open **Live Console**, and press **Start**. Use the [health endpoint](http://localhost:8000/health) to check for `"ready": true` and see which models loaded. Swagger UI is at [localhost:8000/docs](http://localhost:8000/docs).

## Live Demo Audio Routing

For an outgoing call, route the app's intercepted output into a virtual device and select that device as your microphone in the call app. For incoming audio, route the call app's output to a virtual input, capture **System Audio** in S.H.I.E.L.D., and play the moderated copy through headphones.

| Platform | Outgoing call setup |
| --- | --- |
| Linux | Run `scripts/shield.sh call`. Press **Start** in the app, then choose **SHIELD_mic** in your call app. |
| Windows | Install [VB-Cable](https://vb-audio.com/Cable/), then run `.\scripts\shield.ps1 call`. Send the app's intercepted output to **CABLE Input** and choose **CABLE Output** as the call microphone. |
| macOS | Follow the manual startup and use [BlackHole](https://existential.audio/blackhole/) as the virtual audio device. |

For device selection, manual routing, and cleanup, see the [user manual](docs/user-manual.md#4-route-the-audio) and [launcher reference](scripts/README.md). For a scripted walkthrough, see the [demo guide](docs/demo-script.md).

## How it works

```mermaid
flowchart LR
    A["Microphone or routed audio"] --> B["Tauri desktop app"]
    B -->|WebSocket| C["FastAPI<br/>Voice activity detection"]
    C --> D["Speech emotion recognition"]
    D --> E["Whisper ASR<br/>when triggered or via fallback"]
    D --> G["Decision engine"]
    E --> F["Transcript toxicity scoring"]
    F --> G
    G --> H["Live dashboard"]
    G --> I["Buffered playback<br/>Allow, warn, beep, or mute"]
    B -->|Audio buffer| I
```

The desktop app holds audio in a **3-second buffer** by default so moderation decisions can affect audio before it plays. A speech-emotion model flags potentially aggressive utterances for transcription. The default fallback can also transcribe calm utterances when the transcription worker is idle. The decision engine combines the available signals and returns an action for the dashboard and playback. See the [pipeline map](PIPELINE_MAP.md) for the full data flow.

## Evaluation and limitations

On the [D26 evaluation](.superpowers/context/results-and-limitations.md#asr-model-baseen-d26-2026-10-25) with Whisper `base.en`, the pipeline masked or muted **44 of 134** MuTox insults and **0 of 150** clean MuTox clips. The 95th-percentile decision latency was **1.09 seconds** on the evaluated stream. Playback is delayed by the configured buffer, which also limits how much of a flagged phrase can be changed after a decision arrives.

S.H.I.E.L.D. is an English-language, single-machine prototype. Missed insults and identity-term bias remain documented concerns. See the [model card](shield_models/exported/model_card.md) and [evaluation notes](.superpowers/context/results-and-limitations.md#limitations) for the test conditions and known failure modes.

## Repository guide

| Area | What's inside |
| --- | --- |
| [Frontend](frontend/README.md) | React and TypeScript dashboard, plus the Tauri/Rust desktop shell in `frontend/src-tauri/` |
| [Backend](backend/README.md) | FastAPI, WebSocket streaming, sessions, and moderation decisions |
| [Model tooling](shield_models/README.md) | Model training, inference, export, and evaluation |
| [Launcher and routing scripts](scripts/README.md) | Offline startup, virtual audio devices, and demo tools |
| [Project documentation](.superpowers/context/README.md) | Architecture, design decisions, datasets, and development workflow |
| [Privacy and retention](backend/docs/retention_and_auth_policy.md) | Transcript storage, retention settings, and access roles |

## Contributing

Start with the [development workflow](.superpowers/context/development-workflow.md) and [repository guide for contributors and coding assistants](AGENTS.md). Run the checks for the areas you change.

```bash
# From the repository root
backend/venv/bin/python -m pip install -r backend/requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
(cd backend && PYTHONPATH=..:. venv/bin/python -m pytest -q)
PYTHONPATH=. backend/venv/bin/python -m pytest shield_models/tests -q
(cd frontend && npx tsc -b && npx vitest run)
(cd frontend/src-tauri && cargo test)
```

The [CI workflow](.github/workflows/ci.yml) selects jobs based on the files changed in a pull request. Run the real-model smoke test locally with the weights installed and `SHIELD_REAL_MODEL_TESTS=1`.
