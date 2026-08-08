import React, { useCallback, useState } from 'react';
import { Maximize2, Minimize2 } from 'lucide-react';
import { isTauri } from '../../services/nativeAudioBridge';

type WindowMode = 'normal' | 'overlay';

// Overlay window dimensions (compact, always-on-top)
const OVERLAY_WIDTH = 380;
const OVERLAY_HEIGHT = 260;

/**
 * OverlayToggle
 *
 * Toggles between standard desktop window mode and a compact always-on-top
 * overlay suitable for monitoring during a live voice call without blocking
 * input to other applications.
 *
 * Only rendered inside the Tauri webview — hidden in browser dev mode.
 *
 * Tauri APIs used:
 *   window.setAlwaysOnTop(bool)
 *   window.setSize(PhysicalSize)
 *   window.setResizable(bool)
 */
const OverlayToggle: React.FC = () => {
  const [mode, setMode] = useState<WindowMode>('normal');

  const enterOverlay = useCallback(async () => {
    try {
      const { getCurrentWindow } = await import('@tauri-apps/api/window');
      const { PhysicalSize } = await import('@tauri-apps/api/dpi');
      const win = getCurrentWindow();

      // Capture current size so we can restore it
      const currentSize = await win.outerSize();
      sessionStorage.setItem(
        '__shield_prev_window',
        JSON.stringify({ width: currentSize.width, height: currentSize.height }),
      );

      await win.setAlwaysOnTop(true);
      await win.setSize(new PhysicalSize(OVERLAY_WIDTH, OVERLAY_HEIGHT));
      await win.setResizable(false);

      // Signal overlay mode to CSS
      document.getElementById('app-root')?.setAttribute('data-overlay', 'true');
      setMode('overlay');
    } catch (err) {
      console.error('[OverlayToggle] Failed to enter overlay mode:', err);
    }
  }, []);

  const exitOverlay = useCallback(async () => {
    try {
      const { getCurrentWindow } = await import('@tauri-apps/api/window');
      const { PhysicalSize } = await import('@tauri-apps/api/dpi');
      const win = getCurrentWindow();

      const stored = sessionStorage.getItem('__shield_prev_window');
      const { width, height } = stored
        ? JSON.parse(stored)
        : { width: 1280, height: 800 };

      await win.setAlwaysOnTop(false);
      await win.setSize(new PhysicalSize(width, height));
      await win.setResizable(true);
      sessionStorage.removeItem('__shield_prev_window');

      // Restore normal mode CSS
      document.getElementById('app-root')?.setAttribute('data-overlay', 'false');
      setMode('normal');
    } catch (err) {
      console.error('[OverlayToggle] Failed to exit overlay mode:', err);
    }
  }, []);

  // Only show inside the Tauri shell
  if (!isTauri()) return null;

  const isOverlay = mode === 'overlay';

  return (
    <button
      id="overlay-toggle-button"
      onClick={isOverlay ? exitOverlay : enterOverlay}
      title={isOverlay ? 'Exit overlay mode' : 'Enter compact overlay mode'}
      aria-label={isOverlay ? 'Exit overlay mode' : 'Enter compact overlay mode'}
      aria-pressed={isOverlay}
      className={`flex h-7 w-7 items-center justify-center rounded-md border transition-all ${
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
  );
};

export default OverlayToggle;
