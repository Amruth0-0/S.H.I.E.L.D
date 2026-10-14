import { describe, it, expect, afterEach, vi } from 'vitest';
import { act, cleanup, render, screen } from '@testing-library/react';
import { useEffect, useState } from 'react';

// Fake capture hook: real React state plus a spy on the unmount cleanup that
// stops capture in the real hook.
const stopOnUnmount = vi.fn();
vi.mock('../../hooks/useAudioStream', () => ({
  useAudioStream: () => {
    const [status, setStatus] = useState<'idle' | 'streaming'>('idle');
    useEffect(() => () => stopOnUnmount(), []);
    return {
      status,
      isStreaming: status === 'streaming',
      audioSource: 'microphone',
      error: null,
      nativeError: null,
      warning: null,
      startStreaming: async () => setStatus('streaming'),
      pauseStreaming: () => undefined,
      stopStreaming: () => setStatus('idle'),
    };
  },
}));

// Captures the provider's sign-out callback so a test can fire it.
let signOut: () => void = () => undefined;
vi.mock('../AuthContext', () => ({
  useOnSignOut: (cb: () => void) => {
    signOut = cb;
  },
}));

import { AudioStreamProvider, useAudioStreamContext } from '../AudioStreamContext';

afterEach(cleanup);

function ConsoleLike() {
  const { startStreaming } = useAudioStreamContext();
  return <button onClick={() => void startStreaming('microphone')}>start</button>;
}

function DashboardLike() {
  const { isStreaming } = useAudioStreamContext();
  return <p>{isStreaming ? 'streaming' : 'stopped'}</p>;
}

describe('AudioStreamProvider', () => {
  it('keeps capture running when the page that started it unmounts', async () => {
    const { rerender } = render(
      <AudioStreamProvider>
        <ConsoleLike />
      </AudioStreamProvider>,
    );
    await act(async () => screen.getByText('start').click());

    // Navigate: the Console unmounts, the Dashboard mounts.
    rerender(
      <AudioStreamProvider>
        <DashboardLike />
      </AudioStreamProvider>,
    );

    expect(stopOnUnmount).not.toHaveBeenCalled();
    expect(screen.getByText('streaming')).toBeTruthy();
  });

  it('stops capture when the user signs out', async () => {
    render(
      <AudioStreamProvider>
        <ConsoleLike />
        <DashboardLike />
      </AudioStreamProvider>,
    );
    await act(async () => screen.getByText('start').click());
    expect(screen.getByText('streaming')).toBeTruthy();

    act(() => signOut());
    expect(screen.getByText('stopped')).toBeTruthy();
  });

  it('throws outside the provider', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    expect(() => render(<DashboardLike />)).toThrow(/AudioStreamProvider/);
    spy.mockRestore();
  });
});
