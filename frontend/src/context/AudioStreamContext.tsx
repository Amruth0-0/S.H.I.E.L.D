/**
 * AudioStreamContext.tsx
 *
 * One audio capture for the whole app. `useAudioStream` stops capture when
 * the component that owns it unmounts, so it must live above the routes:
 * otherwise leaving the Live Console stopped moderation while the session
 * still showed as live, and each page had its own (disagreeing) capture state.
 */

import React, { createContext, useContext } from 'react';
import { useAudioStream, type UseAudioStreamReturn } from '../hooks/useAudioStream';
import { useOnSignOut } from './AuthContext';

const AudioStreamContext = createContext<UseAudioStreamReturn | null>(null);

export function AudioStreamProvider({ children }: { children: React.ReactNode }) {
  const stream = useAudioStream();
  // No capture without a signed-in user (the session socket is closed on sign-out).
  useOnSignOut(stream.stopStreaming);
  return <AudioStreamContext.Provider value={stream}>{children}</AudioStreamContext.Provider>;
}

export function useAudioStreamContext(): UseAudioStreamReturn {
  const context = useContext(AudioStreamContext);
  if (!context) {
    throw new Error('useAudioStreamContext must be used inside <AudioStreamProvider>');
  }
  return context;
}
