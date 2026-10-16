import React, { useCallback, useRef, useState, useSyncExternalStore } from 'react';
import { Maximize2, Minimize2 } from 'lucide-react';
import { isTauri } from '../../services/nativeAudioBridge';
import {
  currentTauriWindow,
  enterOverlay,
  exitOverlay,
  isOverlayMode,
  overlayErrorMessage,
  setOverlayMode,
  subscribeOverlayMode,
  type WindowSize,
} from '../../services/overlayWindow';

/** How long a failure message stays visible under the button. */
const ERROR_VISIBLE_MS = 8_000;

/**
 * Window size before entering overlay. Module-level: the toggle that enters
 * overlay (navbar) unmounts, and the one in OverlayView restores the size.
 */
const previousSize: { current: WindowSize | null } = { current: null };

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
  const isOverlay = useSyncExternalStore(subscribeOverlayMode, isOverlayMode);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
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
      if (!isOverlay) {
        try {
          previousSize.current = await enterOverlay(win);
          setOverlayMode(true);
        } catch (err) {
          // Undo a half-applied switch (e.g. pinned on top but not resized).
          await exitOverlay(win, previousSize.current).catch(() => {});
          throw err;
        }
      } else {
        await exitOverlay(win, previousSize.current);
        previousSize.current = null;
        setOverlayMode(false);
      }
    } catch (err) {
      showError(err);
    } finally {
      setBusy(false);
    }
  }, [isOverlay, showError]);

  // Only show inside the Tauri shell
  if (!isTauri()) return null;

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
            : 'border-white/10 bg-transparent text-white/60 hover:border-white/20 hover:text-white/60'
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
