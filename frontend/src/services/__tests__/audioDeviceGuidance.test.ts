import { describe, it, expect } from 'vitest';
import {
  detectPlatform,
  nativeErrorGuidance,
  parseNativeError,
  virtualDeviceSetup,
} from '../audioDeviceGuidance';

describe('detectPlatform', () => {
  it('recognises the three desktop OSes', () => {
    expect(detectPlatform('Mozilla/5.0 (Windows NT 10.0; Win64; x64)')).toBe('windows');
    expect(detectPlatform('Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5)')).toBe('macos');
    expect(detectPlatform('Mozilla/5.0 (X11; Linux x86_64)')).toBe('linux');
    expect(detectPlatform('')).toBe('unknown');
  });
});

describe('virtualDeviceSetup', () => {
  it('names the setup tool for each OS', () => {
    expect(virtualDeviceSetup('linux')).toContain('scripts/setup_virtual_sink.sh up');
    expect(virtualDeviceSetup('windows')).toContain('VB-Cable');
    expect(virtualDeviceSetup('macos')).toContain('BlackHole');
  });
});

describe('parseNativeError', () => {
  it('splits the shell\'s "<code>: <message>" rejection', () => {
    const err = parseNativeError(
      'loopback_unavailable: System audio capture needs a virtual audio device, and no input device was found. Install BlackHole 2ch …',
    );
    expect(err.code).toBe('loopback_unavailable');
    expect(err.message).toMatch(/^System audio capture needs a virtual audio device/);
  });

  it('keeps unknown rejections as capture_failed with the raw text', () => {
    expect(parseNativeError('ALSA lib pcm.c: device busy')).toEqual({
      code: 'capture_failed',
      message: 'Could not start audio capture: ALSA lib pcm.c: device busy',
    });
    expect(parseNativeError(new Error('boom')).message).toContain('boom');
    expect(parseNativeError(undefined).message).toMatch(/press Start again/);
  });
});

describe('nativeErrorGuidance', () => {
  it('points missing loopback / driver errors to the virtual device setup', () => {
    expect(nativeErrorGuidance('loopback_unavailable', 'windows')).toContain('VB-Cable');
    expect(nativeErrorGuidance('driver_not_installed', 'linux')).toContain('setup_virtual_sink.sh');
  });

  it('gives OS-specific permission steps', () => {
    expect(nativeErrorGuidance('permission_denied', 'macos')).toContain('Privacy & Security');
  });

  it('adds nothing when the shell message already says what to do', () => {
    expect(nativeErrorGuidance('device_not_found', 'linux')).toBe('');
  });
});
