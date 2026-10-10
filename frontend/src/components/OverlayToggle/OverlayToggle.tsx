import React, { useCallback, useRef, useState } from 'react';
import { Maximize2, Minimize2 } from 'lucide-react';
import { isTauri } from '../../services/nativeAudioBridge';
import {
  currentTauriWindow,
  enterOverlay,
  exitOverlay,
  overlayErrorMessage,
  type WindowSize,
} from '../../services/overlayWindow';

type WindowMode = 'normal' | 'overlay';

/** How long a failure message stays visible under the button. */
const ERROR_VISIBLE_MS = 8_000;

function setOverlayAttribute(on: boolean): void {
  document.getElementById('app-root')?.setAttribute('data-overlay', String(on));
}

/**
 * OverlayToggle
 *
 * Toggles between standard desktop window mode and a compact always-on-top
 * overlay suitable for monitoring during a live voice call without blocking
 * input to other applications (see services/overlayWindow.ts).
 *
 * Only rendered inside the Tauri webview — hidden in browser dev mode.
 * A failed switch is shown under the button and the window is put back into
 * normal mode.
 */
const OverlayToggle: React.FC = () => {
  const [mode, setMode] = useState<WindowMode>('normal');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const previousSize = useRef<WindowSize | null>(null);
  const errorTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showError = useCallback((err: unknown) => {
    console.error('[OverlayToggle] overlay switch failed:', err);
    setError(overlayErrorMessage(err));
    if (errorTimer.current) clearTimeout(errorTimer.current);
    errorTimer.current = setTimeout(() => setError(null), ERROR_VISIBLE_MS);
  }, []);

  const toggle = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const win = await currentTauriWindow();
      if (mode === 'normal') {
        try {
          previousSize.current = await enterOverlay(win);
          setOverlayAttribute(true);
          setMode('overlay');
        } catch (err) {
          // Undo a half-applied switch (e.g. pinned on top but not resized).
          await exitOverlay(win, previousSize.current).catch(() => {});
          throw err;
        }
      } else {
        await exitOverlay(win, previousSize.current);
        previousSize.current = null;
        setOverlayAttribute(false);
        setMode('normal');
      }
    } catch (err) {
      showError(err);
    } finally {
      setBusy(false);
    }
  }, [mode, showError]);

  // Only show inside the Tauri shell
  if (!isTauri()) return null;

  const isOverlay = mode === 'overlay';

  return (
    <div className="relative">
      <button
        id="overlay-toggle-button"
        onClick={() => void toggle()}
        disabled={busy}
        title={isOverlay ? 'Exit overlay mode' : 'Enter compact overlay mode (always on top)'}
        aria-label={isOverlay ? 'Exit overlay mode' : 'Enter compact overlay mode'}
        aria-pressed={isOverlay}
        className={`flex h-7 w-7 items-center justify-center rounded-md border transition-all disabled:opacity-50 ${
          isOverlay
            ? 'border-indigo-500/40 bg-indigo-500/15 text-indigo-400 hover:bg-indigo-500/25'
            : 'border-white/10 bg-transparent text-white/35 hover:border-white/20 hover:text-white/60'
        }`}
      >
        {isOverlay ? (
          <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
        ) : (
          <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
        )}
      </button>
      {error && (
        <p
          role="alert"
          className="absolute right-0 top-9 z-50 w-72 rounded-md border border-red-500/25 bg-red-950/90 px-3 py-2 text-xs text-red-200 shadow-lg"
        >
          {error}
        </p>
      )}
    </div>
  );
};

export default OverlayToggle;
