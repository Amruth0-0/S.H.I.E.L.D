import { describe, it, expect, vi } from 'vitest';
import {
  NORMAL_DEFAULT_SIZE,
  NORMAL_MIN_SIZE,
  OVERLAY_SIZE,
  enterOverlay,
  exitOverlay,
  overlayErrorMessage,
  isOverlayMode,
  setOverlayMode,
  subscribeOverlayMode,
  type OverlayWindowApi,
  type WindowSize,
} from '../overlayWindow';

function fakeWindow(size: WindowSize) {
  const calls: string[] = [];
  const win: OverlayWindowApi = {
    innerSize: vi.fn(async () => size),
    setMinSize: vi.fn(async (s) => {
      calls.push(`min:${s ? `${s.width}x${s.height}` : 'none'}`);
    }),
    setSize: vi.fn(async (s) => {
      calls.push(`size:${s.width}x${s.height}`);
    }),
    setResizable: vi.fn(async (r) => {
      calls.push(`resizable:${r}`);
    }),
    setAlwaysOnTop: vi.fn(async (t) => {
      calls.push(`top:${t}`);
    }),
  };
  return { win, calls };
}

describe('overlay window', () => {
  it('lifts the minimum size before shrinking, so the OS does not clamp it', async () => {
    const { win, calls } = fakeWindow({ width: 1200, height: 760 });
    const previous = await enterOverlay(win);
    expect(previous).toEqual({ width: 1200, height: 760 });
    expect(calls).toEqual([
      'min:none',
      `size:${OVERLAY_SIZE.width}x${OVERLAY_SIZE.height}`,
      'resizable:false',
      'top:true',
    ]);
  });

  it('restores size, minimum and normal stacking on exit', async () => {
    const { win, calls } = fakeWindow(OVERLAY_SIZE);
    await exitOverlay(win, { width: 1400, height: 900 });
    expect(calls).toEqual([
      'top:false',
      'resizable:true',
      'size:1400x900',
      `min:${NORMAL_MIN_SIZE.width}x${NORMAL_MIN_SIZE.height}`,
    ]);
  });

  it('never restores below the normal minimum, and has a default size', async () => {
    const small = fakeWindow(OVERLAY_SIZE);
    await exitOverlay(small.win, { width: 400, height: 300 });
    expect(small.calls).toContain(`size:${NORMAL_MIN_SIZE.width}x${NORMAL_MIN_SIZE.height}`);

    const unknown = fakeWindow(OVERLAY_SIZE);
    await exitOverlay(unknown.win, null);
    expect(unknown.calls).toContain(
      `size:${NORMAL_DEFAULT_SIZE.width}x${NORMAL_DEFAULT_SIZE.height}`,
    );
  });

  it('explains a missing window capability', () => {
    expect(
      overlayErrorMessage(
        'window.set_min_size not allowed. Permissions associated with this command: core:window:allow-set-min-size',
      ),
    ).toMatch(/window permissions/);
    expect(overlayErrorMessage(new Error('boom'))).toMatch(/Could not switch overlay mode: boom/);
  });
});

describe('overlay mode state', () => {
  it('notifies subscribers so the layout can swap to the compact view', () => {
    const seen: boolean[] = [];
    const off = subscribeOverlayMode(() => seen.push(isOverlayMode()));
    setOverlayMode(true);
    setOverlayMode(false);
    off();
    setOverlayMode(true);
    expect(seen).toEqual([true, false]);
    setOverlayMode(false);
  });
});
