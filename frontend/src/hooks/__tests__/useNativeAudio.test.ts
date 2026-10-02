import { describe, it, expect } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useNativeAudio } from '../useNativeAudio';

describe('useNativeAudio hook', () => {
  it('should initialize with default state', () => {
    const { result } = renderHook(() => useNativeAudio());

    expect(result.current.status).toBe('idle');
    expect(result.current.isCapturing).toBe(false);
    expect(result.current.permissionState).toBe('unknown');
    expect(result.current.audioSource).toBe('microphone');
    expect(result.current.nativeError).toBeNull();
  });

  it('should handle requestPermission outside Tauri', async () => {
    const { result } = renderHook(() => useNativeAudio());

    let state: string = 'unknown';
    await act(async () => {
      state = await result.current.requestPermission('microphone');
    });

    expect(state).toBe('unavailable');
    expect(result.current.status).toBe('error');
    expect(result.current.nativeError?.code).toBe('tauri_unavailable');
  });

  it('should handle startCapture outside Tauri gracefully', async () => {
    const { result } = renderHook(() => useNativeAudio());

    await act(async () => {
      await result.current.startCapture('microphone');
    });

    expect(result.current.status).toBe('error');
    expect(result.current.nativeError?.code).toBe('tauri_unavailable');
  });

  it('should reset state on stopCapture', async () => {
    const { result } = renderHook(() => useNativeAudio());

    await act(async () => {
      await result.current.stopCapture();
    });

    expect(result.current.status).toBe('idle');
    expect(result.current.nativeError).toBeNull();
  });
});
