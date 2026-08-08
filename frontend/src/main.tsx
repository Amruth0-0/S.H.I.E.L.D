import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
import App from './App.tsx';

// ─── Mock WebSocket (development only) ───────────────────────────────────────
// Enable by setting VITE_USE_MOCK_WS=true in your .env file.
if (import.meta.env.VITE_USE_MOCK_WS === 'true') {
  import('./services/mock-ws.service').then(({ startMockWs }) => {
    startMockWs(2500);
  });
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
