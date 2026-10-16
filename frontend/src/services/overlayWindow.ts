/**
 * overlayWindow.ts
 *
 * Compact always-on-top "overlay" mode for the Tauri main window.
 *
 * The main window has a minimum size (tauri.conf.json: 900×600), so the
 * minimum must be lifted before shrinking to the overlay size, or the OS
 * clamps the window and nothing visibly changes. Sizes are logical pixels
 * so the overlay looks the same on HiDPI screens.
 *
 * Needs these capabilities (src-tauri/capabilities/default.json):
 *   core:window:allow-set-always-on-top, allow-set-size,
 *   allow-set-min-size, allow-set-resizable (+ the default getters).
 */

export interface WindowSize {
  width: number;
  height: number;
}

/** Logical size of the overlay window. */
export const OVERLAY_SIZE: WindowSize = { width: 380, height: 260 };
/** Must match `minWidth` / `minHeight` of the main window in tauri.conf.json. */
export const NORMAL_MIN_SIZE: WindowSize = { width: 900, height: 600 };
/** Restored size when the pre-overlay size is unknown. */
export const NORMAL_DEFAULT_SIZE: WindowSize = { width: 1200, height: 760 };

/** The window operations overlay mode needs; sizes are logical pixels. */
export interface OverlayWindowApi {
  /** Current inner size in logical pixels. */
  innerSize(): Promise<WindowSize>;
  setMinSize(size: WindowSize | null): Promise<void>;
  setSize(size: WindowSize): Promise<void>;
  setResizable(resizable: boolean): Promise<void>;
  setAlwaysOnTop(onTop: boolean): Promise<void>;
}

/** Adapter over the current Tauri window (lazy-imported so browser mode never loads it). */
export async function currentTauriWindow(): Promise<OverlayWindowApi> {
  const { getCurrentWindow } = await import('@tauri-apps/api/window');
  const { LogicalSize } = await import('@tauri-apps/api/dpi');
  const win = getCurrentWindow();
  const logical = (s: WindowSize) => new LogicalSize(s.width, s.height);
  return {
    async innerSize() {
      const [physical, scale] = await Promise.all([win.innerSize(), win.scaleFactor()]);
      return {
        width: Math.round(physical.width / scale),
        height: Math.round(physical.height / scale),
      };
    },
    setMinSize: (size) => win.setMinSize(size ? logical(size) : null),
    setSize: (size) => win.setSize(logical(size)),
    setResizable: (resizable) => win.setResizable(resizable),
    setAlwaysOnTop: (onTop) => win.setAlwaysOnTop(onTop),
  };
}

/** Shrinks to the overlay and pins it on top; returns the size to restore later. */
export async function enterOverlay(win: OverlayWindowApi): Promise<WindowSize> {
  const previous = await win.innerSize();
  await win.setMinSize(null);
  await win.setSize(OVERLAY_SIZE);
  await win.setResizable(false);
  await win.setAlwaysOnTop(true);
  return previous;
}

/** Restores the normal window (size, minimum, resizable, not on top). */
export async function exitOverlay(
  win: OverlayWindowApi,
  previous: WindowSize | null,
): Promise<void> {
  const target = previous ?? NORMAL_DEFAULT_SIZE;
  await win.setAlwaysOnTop(false);
  await win.setResizable(true);
  await win.setSize({
    width: Math.max(target.width, NORMAL_MIN_SIZE.width),
    height: Math.max(target.height, NORMAL_MIN_SIZE.height),
  });
  await win.setMinSize(NORMAL_MIN_SIZE);
}

/** User-facing text for a failed overlay switch. */
export function overlayErrorMessage(err: unknown): string {
  const text = err instanceof Error ? err.message : String(err ?? '');
  if (/not allowed|permission|capabilit/i.test(text)) {
    return (
      "Overlay mode is blocked by the app's window permissions. Rebuild the desktop app " +
      '(npm run tauri:dev) so src-tauri/capabilities/default.json is applied.'
    );
  }
  return `Could not switch overlay mode${text ? `: ${text}` : '.'} Resize the window manually or restart the app.`;
}

// ─── Overlay mode state ──────────────────────────────────────────────────────
// Which layout to render. AppLayout swaps the pages for the compact OverlayView
// while it is on; the toggle (in either layout) flips it.

let overlayOn = false;
const overlayListeners = new Set<() => void>();

export function isOverlayMode(): boolean {
  return overlayOn;
}

export function setOverlayMode(on: boolean): void {
  overlayOn = on;
  overlayListeners.forEach((l) => l());
}

export function subscribeOverlayMode(listener: () => void): () => void {
  overlayListeners.add(listener);
  return () => overlayListeners.delete(listener);
}
