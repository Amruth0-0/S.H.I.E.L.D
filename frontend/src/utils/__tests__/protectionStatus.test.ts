import { describe, it, expect } from 'vitest';
import { protectionStatus, type ProtectionInput } from '../protectionStatus';

/** Everything up, in the desktop app. */
const OK: ProtectionInput = {
  isDemoMode: false,
  healthChecked: true,
  backendOnline: true,
  modelsReady: true,
  wsStatus: 'connected',
  wsGaveUp: false,
  wsServerError: null,
  hasSession: true,
  sessionError: null,
  captureStatus: 'streaming',
  captureError: null,
  isTauri: true,
  interceptEnabled: true,
  delaySeconds: 3,
  substitutionMode: 'silence',
};

const level = (over: Partial<ProtectionInput>) => protectionStatus({ ...OK, ...over }).level;

describe('protectionStatus', () => {
  it('is protected only when every link is up, and names the delay', () => {
    const s = protectionStatus(OK);
    expect(s.level).toBe('protected');
    expect(s.detail).toContain('3.0 s');
    expect(s.detail).toContain('silenced');
  });

  it('is off when the backend is down, with a retry', () => {
    const s = protectionStatus({ ...OK, backendOnline: false });
    expect(s.level).toBe('off');
    expect(s.title).toContain('BACKEND OFFLINE');
    expect(s.canRetry).toBe(true);
  });

  it('is off when the models are not loaded', () => {
    expect(protectionStatus({ ...OK, modelsReady: false }).title).toContain('MODELS NOT LOADED');
  });

  it('is off when the session could not start, and shows why', () => {
    const s = protectionStatus({ ...OK, hasSession: false, captureStatus: 'idle', sessionError: 'Could not start a session: HTTP 500' });
    expect(s.level).toBe('off');
    expect(s.detail).toContain('HTTP 500');
  });

  it('is idle, not "nominal", before anything starts', () => {
    expect(level({ hasSession: false, captureStatus: 'idle' })).toBe('idle');
    expect(level({ captureStatus: 'idle' })).toBe('idle');
  });

  it('warns while reconnecting, is off once the socket gave up', () => {
    expect(level({ wsStatus: 'disconnected' })).toBe('warning');
    const lost = protectionStatus({ ...OK, wsStatus: 'error', wsGaveUp: true });
    expect(lost.level).toBe('off');
    expect(lost.canRetry).toBe(true);
  });

  it('shows the backend refusal message', () => {
    const s = protectionStatus({ ...OK, wsStatus: 'disconnected', wsServerError: 'Moderation models unavailable: ser' });
    expect(s.level).toBe('off');
    expect(s.detail).toContain('models unavailable');
  });

  it('warns that a pause lets audio through in the desktop app', () => {
    const s = protectionStatus({ ...OK, captureStatus: 'paused' });
    expect(s.level).toBe('warning');
    expect(s.detail).toContain('uncensored');
  });

  it('never claims audio is censored in the browser preview', () => {
    const s = protectionStatus({ ...OK, isTauri: false });
    expect(s.detail).toContain('not delayed or censored');
  });

  it('warns when the delay buffer is turned off', () => {
    expect(level({ interceptEnabled: false })).toBe('warning');
  });

  it('labels Demo Mode first', () => {
    expect(level({ isDemoMode: true, backendOnline: false })).toBe('demo');
  });
});
