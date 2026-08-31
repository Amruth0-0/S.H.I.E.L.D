# S.H.I.E.L.D. Frontend Moderation Dashboard

The interactive React + TypeScript frontend dashboard for the S.H.I.E.L.D. voice moderation platform.

## Architecture

Built using **React 19**, **TypeScript**, **Vite**, and **Tailwind CSS**. It visualizes the outputs of the entire AI pipeline: Speech Emotion Recognition (SER), Automatic Speech Recognition (ASR), Toxicity Detection, and the Decision Engine.

### Component Structure

- **`DashboardPage.tsx`**: Main interactive moderation dashboard.
- **`EmotionChart`**: Visualizes emotion probability distributions over time using Recharts line plots.
- **`ToxicityCard` / `ToxicityChart`**: Displays primary toxicity labels, confidence metrics, and category breakdown bars.
- **`TranscriptViewer`**: Timestamped, scrollable transcript viewer highlighting flagged and muted phrases.
- **`DecisionCard`**: Explains final moderation decisions (ALLOW, WARN, FLAG, MUTE, MASK) with contributing signals and latency metrics.
- **`AudioPlayer`**: Waveform audio player supporting segment playback and visual markers for flagged audio ranges.
- **`SystemStatus`**: Real-time health monitoring of FastAPI REST backend, WebSockets, VAD, and model pipelines.
- **`ExportButton`**: Report exporter supporting structured JSON and formatted plain-text (.txt) formats.

---

## Development & Build

### Requirements
- Node.js >= 18
- npm >= 9

### Commands

```bash
# Install dependencies
npm install

# Start local development server
npm run dev

# Build production bundle & typecheck
npm run build

# Preview production build
npm run preview
```

---

## Integration

The dashboard connects to the FastAPI backend via REST API (`/health`, `/status`, `/sessions`) and low-latency WebSockets (`/ws/audio/{session_id}`). Demo mode fallback with simulated streaming events is automatically available when running without an active backend connection.
