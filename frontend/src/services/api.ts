import type { ApiResponse } from '../types';

export * from './api.service';

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';

export interface SystemStatusData {
  status: string;
  service: string;
  audio_config?: {
    sample_rate: number;
    channels: number;
    chunk_duration_ms: number;
    overlap_ms: number;
  };
  metrics?: {
    active_sessions_count: number;
    total_bytes_received: number;
    total_chunks_produced: number;
    total_speech_chunks: number;
    total_dropped_chunks: number;
  };
}

export const statusApi = {
  /** Fetch real-time system status and streaming metrics from backend */
  async getStatus(): Promise<ApiResponse<SystemStatusData>> {
    try {
      const response = await fetch(`${BASE_URL}/status`);
      if (!response.ok) {
        return { success: false, error: { message: 'Failed to fetch status from backend.' } };
      }
      const data = await response.json();
      return { success: true, data };
    } catch {
      return { success: false, error: { message: 'Backend service unreachable.' } };
    }
  },
};
