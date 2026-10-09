import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';

const invoke = vi.fn();
const listen = vi.fn().mockResolvedValue(() => {});
vi.mock('@tauri-apps/api/core', () => ({ invoke }));
vi.mock('@tauri-apps/api/event', () => ({ listen }));

import { nativeAudioBridge } from '../nativeAudioBridge';
import { loadOutputDevice, saveOutputDevice } from '../playbackConfig';

const setTauri = (on: boolean) => {
  const w = window as unknown as { __TAURI_INTERNALS__?: unknown };
  if (on) w.__TAURI_INTERNALS__ = {};
  else delete w.__TAURI_INTERNALS__;
};

describe('intercepted-audio output device', () => {
  beforeEach(() => {
    localStorage.clear();
    invoke.mockReset().mockResolvedValue(undefined);
    listen.mockClear();
  });

  afterEach(async () => {
    await nativeAudioBridge.stopCapture();
    setTauri(false);
  });

  it('defaults to the system output and round-trips through localStorage', () => {
    expect(loadOutputDevice()).toBe('');
    saveOutputDevice('shield_out');
    expect(loadOutputDevice()).toBe('shield_out');
    saveOutputDevice('');
    expect(loadOutputDevice()).toBe('');
  });

  it('passes the chosen output device to start_audio_capture', async () => {
    setTauri(true);
    await nativeAudioBridge.startCapture('microphone', () => {}, () => {}, 'shield_out');
    expect(invoke).toHaveBeenCalledWith('start_audio_capture', {
      source: 'microphone',
      outputDevice: 'shield_out',
    });
  });

  it('sends null (system default) when no output device is chosen', async () => {
    setTauri(true);
    await nativeAudioBridge.startCapture('system_audio', () => {}, () => {}, '');
    expect(invoke).toHaveBeenCalledWith('start_audio_capture', {
      source: 'system_audio',
      outputDevice: null,
    });
  });

  it('lists output devices from the shell, and none outside Tauri', async () => {
    await expect(nativeAudioBridge.getOutputDevices()).resolves.toEqual([]);
    expect(invoke).not.toHaveBeenCalled();

    setTauri(true);
    invoke.mockResolvedValueOnce(['Built-in Speakers', 'shield_out']);
    await expect(nativeAudioBridge.getOutputDevices()).resolves.toEqual([
      'Built-in Speakers',
      'shield_out',
    ]);
    expect(invoke).toHaveBeenCalledWith('get_output_devices', undefined);
  });
});
