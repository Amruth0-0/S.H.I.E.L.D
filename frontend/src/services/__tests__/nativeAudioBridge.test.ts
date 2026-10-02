import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { isTauri, nativeAudioBridge } from '../nativeAudioBridge';
import type { NativeAudioError } from '../../types';

describe('nativeAudioBridge service', () => {
  const originalTauri = (window as unknown as { __TAURI__?: unknown }).__TAURI__;
  const originalTauriInternals = (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__;

  beforeEach(() => {
    delete (window as unknown as { __TAURI__?: unknown }).__TAURI__;
    delete (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__;
  });

  afterEach(() => {
    if (originalTauri !== undefined) {
      (window as unknown as { __TAURI__?: unknown }).__TAURI__ = originalTauri;
    }
    if (originalTauriInternals !== undefined) {
      (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__ = originalTauriInternals;
    }
  });

  it('should detect when app is NOT running in Tauri environment', () => {
    expect(isTauri()).toBe(false);
  });

  it('should detect when app IS running in Tauri environment', () => {
    (window as unknown as { __TAURI__?: unknown }).__TAURI__ = {};
    expect(isTauri()).toBe(true);
  });

  it('should return unavailable permission state in plain browser context', async () => {
    const state = await nativeAudioBridge.requestPermission('microphone');
    expect(state).toBe('unavailable');
  });

  it('should emit tauri_unavailable error when startCapture is called outside Tauri', async () => {
    let receivedError: NativeAudioError | null = null;

    await nativeAudioBridge.startCapture(
      'microphone',
      () => {},
      (err: NativeAudioError) => {
        receivedError = err;
      }
    );

    expect(receivedError).not.toBeNull();
    expect((receivedError as NativeAudioError | null)?.code).toBe('tauri_unavailable');
    expect(nativeAudioBridge.isCapturing).toBe(false);
  });

  it('should return empty audio devices list in plain browser context', async () => {
    const devices = await nativeAudioBridge.getAudioDevices();
    expect(devices).toEqual([]);
  });
});
