// ─── Severity & Emotion ──────────────────────────────────────────────────────

export type Severity = 'safe' | 'warn' | 'flag' | 'mute';

/**
 * SER labels. The binary gate (default, D24) sends aggressive / non_aggressive;
 * the 7-class heads send the rest (backend fearful/surprised arrive as fear/surprise).
 */
export type Emotion =
  | 'neutral'
  | 'angry'
  | 'fear'
  | 'sad'
  | 'happy'
  | 'disgust'
  | 'surprise'
  | 'aggressive'
  | 'non_aggressive';

export type ModerationAction = 'allow' | 'warn' | 'mask' | 'mute' | 'flag' | 'notify' | 'flag_for_review';

export type SessionStatus = 'active' | 'inactive' | 'flagged';

export type ConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error';

// ─── Predictions ─────────────────────────────────────────────────────────────

export interface EmotionPrediction {
  emotion: Emotion;
  confidence: number; // 0–1
  timestamp: string;  // ISO 8601
}

export interface ToxicityPrediction {
  label: string;      // "toxic" | "offensive" | "safe" | "unknown" (backend labels)
  confidence: number; // 0–1
  timestamp: string;
  isToxic?: boolean;
  score?: number;
}

export interface ToxicityResult {
  isToxic: boolean;
  label: string;
  confidence: number;
  score: number;
  categories?: Record<string, number>;
}

// ─── Moderation Event ────────────────────────────────────────────────────────

export interface ModerationEvent {
  id: string;
  sessionId: string;
  timestamp: string;
  emotion: EmotionPrediction;
  toxicity: ToxicityPrediction;
  transcript: string;
  severity: Severity;
  action: ModerationAction;
  actionTaken?: ModerationAction;
  latencyMs?: number;
  startSec?: number;
  endSec?: number;
  /** Decision engine explanation (backend `ModerationDecision.reason`). */
  reason?: string;
  fusionScore?: number;
  chunkId?: string | null;
}

// ─── Session ─────────────────────────────────────────────────────────────────

export interface Session {
  id: string;
  status: SessionStatus;
  startedAt: string;
  endedAt?: string;
  eventCount: number;
  flaggedCount: number;
}

// ─── Stats ───────────────────────────────────────────────────────────────────

export interface ModerationStats {
  total: number;
  safe: number;
  warned: number;
  flagged: number;
  muted: number;
}

// ─── WebSocket Messages ───────────────────────────────────────────────────────

export type WsMessageType =
  | 'moderation_event'
  | 'session_started'
  | 'session_ended'
  | 'processing_status'
  | 'error'
  | 'ping'
  | 'pong'
  | 'chunk_processed'
  | 'chunk_filtered'
  | 'chunk_decision'
  | 'transcript'
  | 'connection_established';

export interface WsMessage<T = unknown> {
  type: WsMessageType;
  payload: T;
}

/** Payload emitted by the backend on `chunk_processed` WebSocket messages. */
export interface ChunkProcessedEvent {
  type: 'chunk_processed';
  chunk_id: string;
  session_id: string;
  start_ms: number;
  end_ms: number;
  start_chunk_idx: number;
  end_chunk_idx: number;
  is_speech: boolean;
  speech_ratio: number;
  status?: string;
}

/** Decision action names as produced by the backend decision engine. */
export type BackendModerationAction = 'allow' | 'warn' | 'mask' | 'mute' | 'flag_for_review';

/**
 * Payload of `chunk_decision` WebSocket messages: a moderation decision for
 * the inclusive range of absolute shell seqs `[start_chunk_idx, end_chunk_idx]`,
 * forwarded to the native shell's delay-buffer intercept.
 */
export interface ChunkDecisionEvent {
  type: 'chunk_decision';
  chunk_id: string;
  session_id: string;
  start_chunk_idx: number;
  end_chunk_idx: number;
  action: BackendModerationAction;
  /** Early decision from a partial transcript of an utterance still being spoken (D23). */
  partial?: boolean;
}

/**
 * Payload of `transcript` WebSocket messages (live transcript, D22): one per
 * transcribed utterance, clean ones included. Clean lines are shown but not
 * stored by default (`persisted` false); flagged ones also arrive as a
 * `moderation_event` with id `eventId`.
 */
export interface TranscriptEvent {
  /** Stable per utterance window: `<sessionId>:<startChunkIdx>` (its first seq). */
  id: string;
  sessionId: string;
  timestamp: string;
  /** Empty only for a window that was acted on without words (e.g. an SER-only warn). */
  text: string;
  action: ModerationAction;
  severity: Severity;
  toxicityScore: number;
  startSec: number;
  endSec: number;
  startChunkIdx: number;
  endChunkIdx: number;
  eventId: string | null;
  persisted: boolean;
  /** Transcribed although SER did not trigger (calm-speech fallback / live transcript mode). */
  untriggered: boolean;
  /** The utterance so far (D23); the whole-utterance line with the same id replaces it. */
  partial?: boolean;
}

// ─── API Responses ────────────────────────────────────────────────────────────

export interface ApiSuccess<T> {
  success: true;
  data: T;
}

export interface ApiError {
  success: false;
  error: {
    message: string;
    /** HTTP status as a string ("0" = unreachable), when known. */
    code?: string;
  };
}

export type ApiResponse<T> = ApiSuccess<T> | ApiError;

// ─── Chart Data ───────────────────────────────────────────────────────────────

export interface ChartDataPoint {
  time: string;      // formatted time label
  value: number;     // 0–100 (percentage)
  label?: string;
}

/** One utterance: its dominant emotion's confidence; null for the other emotions. */
export type EmotionChartPoint = { time: string } & Record<Emotion, number | null>;

// ─── Native Audio / Tauri IPC ────────────────────────────────────────────────

export type AudioSource = 'microphone' | 'system_audio';

export type NativePermissionState =
  | 'unknown'
  | 'granted'
  | 'denied'
  | 'unavailable';

export type NativeAudioErrorCode =
  | 'permission_denied'
  | 'device_not_found'
  | 'loopback_unavailable'
  | 'driver_not_installed'
  | 'capture_failed'
  | 'tauri_unavailable';

export interface NativeAudioError {
  code: NativeAudioErrorCode;
  message: string;   // human-readable, safe to surface in UI
}

/** Non-fatal fallbacks reported by the shell's `capture_warning` event. */
export type NativeAudioWarningCode =
  | 'loopback_fallback'       // no loopback device: capturing the default input
  | 'output_device_missing'   // chosen Intercepted Audio Output not found
  | 'playback_loop_guard'     // playback off to avoid an echo loop
  | 'no_output_device';       // headless: nothing to play censored audio on

export interface NativeAudioWarning {
  code: NativeAudioWarningCode;
  message: string;   // human-readable, safe to surface in UI
}

// ─── Processing Pipeline ─────────────────────────────────────────────────────

export type ProcessingStage =
  | 'idle'
  | 'capturing'
  | 'emotion_detection'
  | 'transcription'
  | 'toxicity_analysis'
  | 'decision';

/** Payload of `processing_status` messages, emitted by the backend inference worker on stage changes. */
export interface ProcessingStatusEvent {
  stage: ProcessingStage;
  sessionId: string;
  chunkIndex: number;        // monotonically increasing
  elapsedMs?: number;        // time spent on the current stage so far
}

// ─── Audio File Upload ────────────────────────────────────────────────────────

export type AudioFileFormat = 'wav' | 'mp3' | 'flac';

/**
 * Response of POST /sessions/{id}/analyze and /analyze-text: the most severe
 * decision as the summary, plus every persisted decision as an event.
 * `eventId` is '' when nothing triggered moderation.
 */
export interface AudioUploadResult {
  sessionId: string;
  eventId: string;
  transcript: string;
  emotion: EmotionPrediction;
  toxicity: ToxicityPrediction;
  severity: Severity;
  action: ModerationAction;
  reason?: string;
  events?: ModerationEvent[];
  chunksAnalyzed?: number;
  speechChunks?: number;
  durationSec?: number;
}

// ─── Dashboard — Issue #6 ─────────────────────────────────────────────────────

export interface TranscriptSegment {
  id: string;
  startMs: number;       // offset from session start in milliseconds
  endMs: number;
  text: string;
  isFlagged: boolean;    // highlighted if action is warn/flag/mute
  action: ModerationAction;
  severity: Severity;
}

export interface ModerationReport {
  sessionId: string;
  generatedAt: string;   // ISO 8601
  processingMs: number;  // end-to-end pipeline latency
  emotion: EmotionPrediction;
  toxicity: ToxicityPrediction;
  transcript: string;
  segments: TranscriptSegment[];
  severity: Severity;
  action: ModerationAction;
  reason: string;
}

export type SystemServiceName =
  | 'backend'
  | 'websocket'
  | 'ser_model'
  | 'asr_model'
  | 'toxicity_model';

export type SystemServiceStatus = 'online' | 'offline' | 'degraded' | 'loading';

export interface SystemServiceState {
  name: SystemServiceName;
  label: string;
  status: SystemServiceStatus;
  latencyMs?: number;
  detail?: string;       // e.g. model version, error message
}

/**
 * Engine settings the backend reports as /health `pipeline.config`
 * (backend/pipeline/factory.py `engine_config`; shown in SettingsPage "Decision Rules").
 */
export interface EngineConfig {
  toxicityModel?: string;
  asrFallback?: string;
  /** Live transcript mode (`PIPELINE_TRANSCRIBE_ALL`, D22): every utterance is transcribed. */
  transcribeAll?: boolean;
  /** Streaming partial transcripts (`PIPELINE_PARTIAL_ASR`, D23): off | triggered | all. */
  partialAsr?: string;
  toxicityThreshold?: number;
  offensiveThreshold?: number;
  fusionMuteThreshold?: number;
  fusionMaskThreshold?: number;
  toxicMaskIgnoresEmotion?: boolean;
  /** Voice-activity engine: `webrtc`, `energy_adaptive` or `energy_fixed` (D21 backends). */
  vadEngine?: string;
}
