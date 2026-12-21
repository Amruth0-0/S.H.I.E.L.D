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
| `/` | Home | What the system does (3 s delay buffer, pipeline) + demo CTA |
| `/console` | Live Console | Protection status, input level meter, controls and the live feed |
| `/dashboard` | Live Dashboard | Feature-rich view: emotion/toxicity charts, tabbed detail panels, export |
| `/upload` | Upload | Drag-and-drop audio file analysis (`POST /sessions/{id}/analyze`): every decision with its time range, a "nothing to moderate" state, retryable errors |
| `/analytics` | Analytics | Persisted totals, daily trend and top sessions (`/analytics/*`) plus live-feed charts |
| `/sessions`, `/sessions/:id` | — | Redirect to `/history`, `/history/:id` (the old Sessions pages were removed) |
| `/history` | History | Paginated past sessions and decisions (`/history/*`) |
| `/review` | Review | Human review queue: mark saved decisions correct, false positive or false negative with a note (`POST /analytics/fp-fn/reviews`); moderators and admins also see FP/FN rates and the dialect bias report. Hidden in a guest demo |
| `/settings` | Settings | Backend + model health (`GET /health`), delay buffer, output device, demo mode |

### Backend API shapes

Pages talk to the FastAPI backend through `src/services/`; each adapter turns
the backend's response into the UI type, so pages never see raw shapes:

| Endpoint | Adapter | Notes |
|----------|---------|-------|
| `GET/POST /sessions`, `GET /sessions/{id}` | `normaliseSession` (`api.service.ts`) | snake_case live stats (`session_id`, `created_at`, no event counts) → `Session`; unknown counts show as "—" |
| `POST /sessions/{id}/analyze` | `moderationApi.uploadFile` | raw file body; refresh-on-401 like `apiFetch`; 413 / 415 / 503 mapped to actionable text (`uploadErrorMessage`) |
| `GET /analytics/sessions/summary` | `normaliseSummaryRow` (`analytics.service.ts`) | pandas output: `total_decisions: null`, `is_active: 0/1`, `ended_at: "NaT"` |
| `/history/sessions` + `/decisions`, `GET /analytics/fp-fn/reviews?session_id=` | `useReviewQueue.ts` | pages through sessions the caller can read and decisions within those sessions, joined with each decision's latest review. The queue shows available rows if a session request fails. A false positive is sent with `correct_action: "allow"`, and a false negative with the action the reviewer picks |
| `GET /health` | `modelServiceStates` (`useSystemStatus.ts`) | reads `pipeline.models.{ser,asr,toxicity}`; mock models show as Degraded |
| `GET /health` | `parseEngineConfig` (`useHealthCheck.ts`) | reads `pipeline.config` **if present** (not sent yet) for Settings → Decision Rules; without it the defaults are shown and labelled as such |

Errors use FastAPI's `detail` (422 validation lists are joined); a bare 5xx or
an unreachable backend gets a status-specific message (`errorMessageFor`,
`UNREACHABLE_MESSAGE` in `http.ts`). Data pages distinguish *loading*, *error
before any data*, *error with stale data* and *empty*. The Moderation
Thresholds sliders in Settings are stored in the browser only; the backend's
decision engine uses its own `PIPELINE_*` thresholds.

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

1. **When signed in** — `SessionContext` connects to the generic base URL
   (`/ws`) for control messages.
2. **On session start** — `SessionContext` sees the new `activeSession` and
   calls `wsService.reconnect(sessionUrl, refreshUrl)` to move to the audio
   endpoint. All event listeners are preserved across the reconnect.

`useWebSocket` only reports status (`connectionStatus`, `gaveUp`,
`serverError`) and offers `retry()`; it never opens a socket itself.

### Reconnects

- Every automatic retry rebuilds the URL with `refreshUrl`, so a token that
  expired (60 min) is replaced instead of being re-sent.
- Backoff 1, 2, 4, 8, then 10 s (capped); after 10 failed tries the service
  gives up (`gaveUp`, status `error`) and the Console offers **Retry**.
- Close codes 1003, 1008 and 1009 are never retried; the backend's
  `{type: "error"}` message (e.g. `models_unavailable`) is kept as
  `serverError` and shown on the Console.
- Tests: `src/services/__tests__/websocketService.test.ts`.

### Engine settings in `/health`

Settings → Decision Rules shows the running backend's real settings from
`/health` → `pipeline.config` (implemented in `backend/pipeline/factory.py`,
`engine_config`; the table falls back to the defaults when it is absent):

```json
"pipeline": { "mode": "real", "ready": true, "models": { },
  "config": { "toxicity_model": "spoken", "asr_fallback": "idle",
              "toxicity_threshold": 0.7, "offensive_threshold": 0.5,
              "fusion_mute_threshold": 0.7, "fusion_mask_threshold": 0.55,
              "toxic_mask_ignores_emotion": false } }
```

Source: `PIPELINE_TOXICITY_MODEL`, `PIPELINE_ASR_FALLBACK`,
`PIPELINE_TOXICITY_THRESHOLD`, `PIPELINE_OFFENSIVE_THRESHOLD`,
`PIPELINE_FUSION_MUTE_THRESHOLD` (or the thresholds file's `fusion_theta`),
`PIPELINE_FUSION_MASK_THRESHOLD`, `PIPELINE_TOXIC_MASK_IGNORES_EMOTION`
(`backend/config/settings.py`), via `PipelineRuntime.describe()`.

### Protection status

The Console's top line comes from `utils/protectionStatus.ts` (pure, tested in
`utils/__tests__/protectionStatus.test.ts`) via `hooks/useProtectionStatus.ts`:
backend health (`useHealthCheck`, one shared 15 s poller), model readiness,
WebSocket state, session, capture and the delay-buffer settings.

---

## Accessibility rules

- Text contrast: on the black background use `text-white/50` or brighter
  (about 5.3:1; `/40` is 3.7:1 and fails WCAG AA), and `text-slate-400` rather
  than `slate-500/600`.
- Motion: `index.css` stops CSS animation under `prefers-reduced-motion`;
  charts pass `isAnimationActive={!usePrefersReducedMotion()}`.
- Live regions: the Console feed is `role="log"`, its status line `role="status"`.
- Emoji are never the only label (`role="img"` + `aria-label`); toggles use
  `aria-pressed`; menus close on Escape and return focus.

---

## Demo Mode

Demo mode simulates the entire pipeline without a running backend.

### How to activate

- On the login page, click **Try the demo — no backend or account needed**
  (the expo fallback: works with the backend down), **or**
- Click **Try Live Demo** on the home page, **or**
- Go to `/settings` → Demo Mode → **Launch Demo**

Without an account, History, Analytics, Review and Sessions show a "sign in" page
(`components/Auth/RequiresAccount.tsx`) instead of calling the API, and the
Console's text analysis is off (it needs the real models). Demo Mode survives a
reload of the window (`sessionStorage` key `shield_demo`); the script restarts.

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
| Microphone capture | `getUserMedia` (Web Audio) | Native capture (cpal) via IPC |
| System audio loopback | ❌ Not available | ✅ needs a virtual audio device (below) |
| Overlay / always-on-top | ❌ Button hidden | ✅ `OverlayToggle` → `services/overlayWindow.ts` |
| Audio permissions | Browser prompt | OS-level request via IPC |

`src-tauri/` is managed by the Native Shell Agent. The frontend degrades
gracefully to browser mode when Tauri is not present.

### Audio device errors and warnings

The shell writes every audio message in `src-tauri/src/audio/guidance.rs`
with the fix for the current OS:

- **Start failures** reject `start_audio_capture` with `"<code>: <message>"`
  (`device_not_found`, `loopback_unavailable`, `capture_failed`);
  `parseNativeError` (`services/audioDeviceGuidance.ts`) turns that into a
  `NativeAudioError` and `NativeErrorBanner` shows it.
- **Non-fatal fallbacks** arrive as `capture_warning` events
  (`loopback_fallback`, `output_device_missing`, `playback_loop_guard`,
  `no_output_device`) and show as an amber `NativeWarningBanner`; capture keeps
  running.

Virtual audio device per OS (also shown in Settings → Intercepted Audio Output):

| OS | Setup |
|----|-------|
| Linux | `scripts/setup_virtual_sink.sh up`, start capture, then `… listen` (censor what you hear) or `… speak` (censor your voice). cpal only lists ALSA names, so the script moves the streams. |
| Windows | Install [VB-Cable](https://vb-audio.com/Cable/); choose **CABLE Input** as Intercepted Audio Output and **CABLE Output** as the call app's microphone. |
| macOS | Install [BlackHole 2ch](https://existential.audio/blackhole/); choose it as Intercepted Audio Output and as the call app's microphone. |

### Overlay mode

The overlay button (navbar, desktop app only) shrinks the window to 380×260
logical px and pins it on top. The main window has a 900×600 minimum
(`tauri.conf.json`), so the minimum is lifted first and restored on exit; this
needs `core:window:allow-set-min-size` in `src-tauri/capabilities/default.json`.
A failed switch is shown under the button and the window is put back.

---

## Project Structure

```
src/
├── components/          # Reusable UI components (each in own folder + index.ts)
│   ├── layout/          # AppLayout (swaps in OverlayView in overlay mode), Navbar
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
│   ├── useAudioStream.ts  # Unified audio capture (Tauri + browser), owned by context/AudioStreamContext.tsx
│   ├── useWebSocket.ts    # WS status, retry, send/subscribe (SessionContext connects)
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
npm test           # vitest (jsdom)
npx tsc -b         # Type-check only
cd src-tauri && cargo test   # native shell tests
```

Bundle: Login, Home and the Live Console are in the main chunk (~306 kB,
95 kB gzip); Dashboard, Upload, History, Analytics, Review and Settings load on first
visit (`React.lazy` in `routes.tsx`), and recharts comes with them.

Test coverage worth knowing: WebSocket reconnect and token refresh
(`websocketService.test.ts`, `http.test.ts`), the live feed's dedupe, order and
200-event cap (`useModerationEvents.test.ts`), the Console status line
(`protectionStatus.test.ts`), the input meter (`inputLevel.test.ts`) and
capture surviving navigation and sign-out (`AudioStreamContext.test.tsx`).
