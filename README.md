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

- Python 3.11
- PyTorch
- Hugging Face Transformers
- OpenAI Whisper
- Librosa
- NumPy
- WebRTC VAD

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

## Live Demo Audio Routing

S.H.I.E.L.D. holds audio in a delay buffer (2 s by default) and plays a censored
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