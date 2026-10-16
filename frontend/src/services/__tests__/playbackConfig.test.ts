import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';

const invoke = vi.fn().mockResolvedValue(undefined);
vi.mock('@tauri-apps/api/core', () => ({ invoke }));

import {
  DEFAULT_PLAYBACK_PREFS,
  applyPlaybackConfig,
  loadPlaybackPrefs,
  savePlaybackPrefs,
} from '../playbackConfig';

describe('playbackConfig', () => {
  beforeEach(() => {
    localStorage.clear();
    invoke.mockClear();
  });

  afterEach(() => {
    delete (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__;
  });

  it('round-trips prefs through localStorage', () => {
    expect(loadPlaybackPrefs()).toEqual(DEFAULT_PLAYBACK_PREFS);
    const prefs = { delaySeconds: 3.5, interceptEnabled: false, substitutionMode: 'beep' as const };
    savePlaybackPrefs(prefs);
    expect(loadPlaybackPrefs()).toEqual(prefs);
  });

  it('defaults to a 3 s delay but keeps a saved one (D19)', () => {
    expect(loadPlaybackPrefs().delaySeconds).toBe(3.0);
    localStorage.setItem('shield_delay_seconds', '2');
    expect(loadPlaybackPrefs().delaySeconds).toBe(2);
  });

  it('sends set_playback_config to the native shell', async () => {
    (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__ = {};
    await expect(
      applyPlaybackConfig({ delaySeconds: 1.5, interceptEnabled: true, substitutionMode: 'beep' }),
    ).resolves.toBe(true);
    expect(invoke).toHaveBeenCalledWith('set_playback_config', {
      delaySeconds: 1.5,
      interceptEnabled: true,
      substitutionMode: 'beep',
    });
  });

  it('is a no-op outside Tauri', async () => {
    await expect(applyPlaybackConfig(DEFAULT_PLAYBACK_PREFS)).resolves.toBe(false);
    expect(invoke).not.toHaveBeenCalled();
  });
});
