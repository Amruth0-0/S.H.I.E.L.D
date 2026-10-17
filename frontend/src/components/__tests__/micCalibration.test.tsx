import { describe, it, expect, afterEach, beforeEach, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';

import { _resetLevelForTests, markBackendChunk, publishLevel } from '../../services/inputLevel';

const capture = {
  isStreaming: false,
  startStreaming: vi.fn(async () => {}),
  stopStreaming: vi.fn(),
};
vi.mock('../../context/AudioStreamContext', () => ({ useAudioStreamContext: () => capture }));
vi.mock('../../hooks/useHealthCheck', () => ({ useHealthCheck: () => ({ engineConfig: { vadEngine: 'webrtc' } }) }));

import MicCalibration from '../MicCalibration';

beforeEach(() => {
  vi.useFakeTimers();
  _resetLevelForTests();
  capture.startStreaming.mockClear();
  capture.stopStreaming.mockClear();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

async function speak(rms: number, backendHeardSpeech: boolean) {
  for (let t = 0; t <= 5_200; t += 250) {
    act(() => {
      publishLevel(t % 1000 < 500 ? rms : rms / 30);
      if (backendHeardSpeech && t === 1_000) markBackendChunk(true);
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
  }
}

describe('MicCalibration', () => {
  it('starts capture, measures a quiet headset, recommends gain and stops capture again', async () => {
    render(<MicCalibration />);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Calibrate microphone' }));
    });
    expect(capture.startStreaming).toHaveBeenCalledTimes(1);

    await speak(0.008, false); // AB13X at 100%: about -42 dBFS
    expect(capture.stopStreaming).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Too quiet/)).toBeTruthy();
    expect(screen.getByText(/speech detection needs -44 dB \(webrtc VAD\)/)).toBeTruthy();
    expect(screen.getByText(/detected no speech/)).toBeTruthy();
    expect(screen.getByText(/raise the input gain by 16 dB/)).toBeTruthy();
  });

  it('reports a good level and that the backend heard speech', async () => {
    render(<MicCalibration />);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Calibrate microphone' }));
    });
    await speak(0.05, true);
    expect(screen.getByText(/Level is good/)).toBeTruthy();
    expect(screen.getByText(/The backend detected speech/)).toBeTruthy();
    expect(screen.queryByText(/Recommended:/)).toBeNull();
  });

  it('gives up when no audio arrives', async () => {
    render(<MicCalibration />);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Calibrate microphone' }));
    });
    await act(async () => {
      vi.advanceTimersByTime(9_000);
    });
    expect(screen.getByRole('alert').textContent).toMatch(/No audio arrived/);
    expect(capture.stopStreaming).toHaveBeenCalledTimes(1);
  });
});
