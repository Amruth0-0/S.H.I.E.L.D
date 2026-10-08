import { useCallback, useRef, useState } from 'react';
import { moderationApi } from '../services/api.service';
import type { AudioFileFormat, AudioUploadResult } from '../types';

// Accepted audio MIME types mapped to format labels
const ACCEPTED_TYPES: Record<string, AudioFileFormat> = {
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
  'audio/flac': 'flac',
  'audio/x-flac': 'flac',
};

// Accepted file extensions (fallback for browsers that don't report correct MIME)
const ACCEPTED_EXTENSIONS = ['.wav', '.mp3', '.flac'];

// Matches the backend's MAX_UPLOAD_BYTES (POST /sessions/{id}/analyze)
const MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024;

type UploadStatus = 'idle' | 'validating' | 'uploading' | 'success' | 'error';

interface UseFileUploadReturn {
  status: UploadStatus;
  progress: number;               // 0–100
  selectedFile: File | null;
  validationError: string | null;
  uploadError: string | null;
  result: AudioUploadResult | null;
  isDragOver: boolean;
  onDragEnter: (e: React.DragEvent) => void;
  onDragLeave: (e: React.DragEvent) => void;
  onDragOver: (e: React.DragEvent) => void;
  onDrop: (e: React.DragEvent) => void;
  onFileSelect: (file: File) => void;
  upload: (sessionId: string) => Promise<void>;
  reset: () => void;
}

/**
 * useFileUpload
 *
 * Manages drag-and-drop + click-to-select audio file uploads.
 * Validates format (WAV, MP3, FLAC) and size before upload.
 * Reports upload progress via onProgress callback to the API service.
 */
export function useFileUpload(): UseFileUploadReturn {
  const [status, setStatus] = useState<UploadStatus>('idle');
  const [progress, setProgress] = useState(0);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [result, setResult] = useState<AudioUploadResult | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const dragCounterRef = useRef(0); // tracks nested drag-enter/leave events

  // ─── Validation ──────────────────────────────────────────────────────────

  function validateFile(file: File): string | null {
    const ext = '.' + file.name.split('.').pop()?.toLowerCase();
    const isMimeAccepted = ACCEPTED_TYPES[file.type] !== undefined;
    const isExtAccepted = ACCEPTED_EXTENSIONS.includes(ext);

    if (!isMimeAccepted && !isExtAccepted) {
      return `Unsupported format "${ext}". Please upload a WAV, MP3, or FLAC file.`;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      return `File too large (${(file.size / 1024 / 1024).toFixed(1)} MB). Maximum allowed is 25 MB.`;
    }
    return null;
  }

  // ─── File Selection ───────────────────────────────────────────────────────

  const onFileSelect = useCallback((file: File) => {
    setStatus('validating');
    setValidationError(null);
    setUploadError(null);
    setResult(null);
    setProgress(0);

    const error = validateFile(file);
    if (error) {
      setValidationError(error);
      setStatus('error');
      return;
    }

    setSelectedFile(file);
    setStatus('idle');
  }, []);

  // ─── Drag Handlers ────────────────────────────────────────────────────────

  const onDragEnter = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    dragCounterRef.current++;
    setIsDragOver(true);
  }, []);

  const onDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    dragCounterRef.current--;
    if (dragCounterRef.current === 0) setIsDragOver(false);
  }, []);

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault(); // required to allow drop
  }, []);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    dragCounterRef.current = 0;
    setIsDragOver(false);

    const file = e.dataTransfer.files[0];
    if (file) onFileSelect(file);
  }, [onFileSelect]);

  // ─── Upload ───────────────────────────────────────────────────────────────

  const upload = useCallback(async (sessionId: string) => {
    if (!selectedFile) return;

    setStatus('uploading');
    setUploadError(null);
    setProgress(0);

    const apiResult = await moderationApi.uploadFile(
      sessionId,
      selectedFile,
      setProgress,
    );

    if (apiResult.success) {
      setResult(apiResult.data);
      setProgress(100);
      setStatus('success');
    } else {
      setUploadError(apiResult.error.message);
      setStatus('error');
    }
  }, [selectedFile]);

  // ─── Reset ────────────────────────────────────────────────────────────────

  const reset = useCallback(() => {
    setStatus('idle');
    setProgress(0);
    setSelectedFile(null);
    setValidationError(null);
    setUploadError(null);
    setResult(null);
    setIsDragOver(false);
    dragCounterRef.current = 0;
  }, []);

  return {
    status,
    progress,
    selectedFile,
    validationError,
    uploadError,
    result,
    isDragOver,
    onDragEnter,
    onDragLeave,
    onDragOver,
    onDrop,
    onFileSelect,
    upload,
    reset,
  };
}
