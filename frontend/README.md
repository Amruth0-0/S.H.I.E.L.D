# S.H.I.E.L.D. Frontend

> **S**peech **H**arm **I**dentification & **E**motion-aware **L**ive **D**etection  
> Real-time, AI-powered voice moderation platform — browser + Tauri desktop.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Framework | React 19 + Vite 8 |
| Language | TypeScript 6 |
| Styling | Tailwind CSS v4 |
| Charts | Recharts 3 |
| Routing | React Router v7 |
| HTTP | Axios |
| Icons | Lucide React |
| Desktop shell | Tauri 2 (optional) |

---

## Getting Started

```bash
# Install dependencies
cd frontend
npm install

# Start the dev server (http://localhost:5173)
npm run dev

# Type-check without emitting
npx tsc --noEmit
```

> The backend is **not required** in demo mode. Click **Try Live Demo** on the
> home page to simulate the full pipeline without any running services.

---

## Feature Map

| Route | Page | Description |
|-------|------|-------------|
| `/` | Home | Landing page with animated background + demo CTA |
| `/console` | Live Console | Compact two-column moderation view: waveform + timeline |
| `/dashboard` | Live Dashboard | Feature-rich view: emotion/toxicity charts, tabbed detail panels, export |
| `/upload` | Upload | Drag-and-drop audio file analysis with full pipeline visualization |
| `/analytics` | Analytics | Historical aggregated emotion & toxicity charts |
| `/sessions` | Sessions | Table of all past moderation sessions |
| `/sessions/:id` | Session Detail | Full event log + transcript for a single session |
| `/settings` | Settings | Backend health, threshold sliders, demo mode controls |

---

## Environment Variables

Copy `frontend/.env.example` to `frontend/.env` (`.env` is git-ignored):

```dotenv
# Backend REST API base URL
VITE_API_BASE_URL=http://localhost:8000

# Backend WebSocket base URL (generic; session path is appended at runtime)
VITE_WS_URL=ws://localhost:8000/ws

# Set to "true" to use the mock WebSocket instead of the real backend
VITE_USE_MOCK_WS=false
```

Never put secrets in `VITE_*` variables — they are baked into the JS bundle.
WebSockets authenticate with the signed-in user's JWT access token.

---

## WebSocket Contract

The backend WebSocket endpoint is **session-scoped**:

```
ws://localhost:8000/ws/audio/{session_id}?token={JWT access token}
```

`session_id` comes from `POST /sessions` (server-issued, owned by the caller).
The token is refreshed before each connect (`services/wsAuth.ts`). The backend
rejects a session id that is already live or owned by another user, frames
over 64 KiB (close 1009) and odd-length PCM frames (close 1003).

### Two-phase connection strategy

1. **On app mount** — `useWebSocket` connects to the generic base URL (`/ws`)
   for control messages and health signals.
2. **On session start** — `SessionContext` detects the new `activeSession` and
   calls `wsService.reconnect(sessionUrl)` to upgrade to the audio endpoint.
   All event listeners are preserved across the reconnect.

The `useWebSocket` hook also exposes `reconnectToSession(sessionId)` for
callers that need to trigger this manually.

---

## Demo Mode

Demo mode simulates the entire pipeline without a running backend.

### How to activate

- Click **Try Live Demo** on the home page, **or**
- Go to `/settings` → Demo Controls → **Start Demo**

### What it simulates

| Stage | Simulated behaviour |
|-------|-------------------|
| Session | Creates a fake active session |
| Audio capture | Bypassed (no microphone required) |
| WebSocket | Uses `MockWebSocketService` — no real WS connection |
| Processing pipeline | Animates through all 5 stages |
| Moderation events | 18 pre-scripted scenarios played in sequence |
| Charts | Populate in real-time from scripted events |

### Stopping demo mode

- Click **Exit Demo** in the navbar, **or**
- Click **Stop Demo** in Settings

---

## Tauri Integration

The app detects Tauri at runtime via `isTauri()` in
`src/services/nativeAudioBridge.ts`.

| Feature | Browser | Tauri |
|---------|---------|-------|
| Microphone capture | `getUserMedia` | Native IPC via Tauri plugin |
| System audio loopback | ❌ Not available | ✅ via `audio-loopback` plugin |
| Overlay / always-on-top | ❌ Button hidden | ✅ `OverlayToggle` resizes window |
| Audio permissions | Browser prompt | OS-level request via IPC |

`src-tauri/` is managed by the Native Shell Agent. The frontend degrades
gracefully to browser mode when Tauri is not present.

---

## Project Structure

```
src/
├── components/          # Reusable UI components (each in own folder + index.ts)
│   ├── layout/          # AppLayout, Navbar, Sidebar, TopBar
│   ├── AudioWaveform/   # Animated waveform bars
│   ├── EmotionChart/    # Recharts line chart of 7 emotions
│   ├── ToxicityChart/   # Recharts area chart of toxicity score
│   ├── ModerationTimeline/  # Scrollable list of ModerationCards
│   └── ...              # 20+ more components
├── context/             # React context providers
│   ├── DemoContext.tsx  # Demo mode state + mock pipeline
│   ├── ModerationContext.tsx  # Event accumulation + stats
│   └── SessionContext.tsx     # Session lifecycle + WS session binding
├── hooks/               # Custom React hooks
│   ├── useAudioStream.ts  # Unified audio capture (Tauri + browser)
│   ├── useWebSocket.ts    # WS connection + session reconnect
│   └── ...
├── pages/               # Route-level page components
├── services/            # Side-effect services (API, WS, demo, native bridge)
├── types/               # TypeScript type definitions
└── utils/               # Formatters, colour tokens
```

---

## Scripts

```bash
npm run dev        # Start Vite dev server
npm run build      # Build production bundle (tsc + vite build)
npm run preview    # Preview production build locally
npm run lint       # Lint with oxlint
npx tsc --noEmit   # Type-check only (no output)
```
