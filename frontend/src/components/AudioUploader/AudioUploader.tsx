import React, { useRef } from 'react';
import { Upload, File, X, CheckCircle, AlertTriangle } from 'lucide-react';
import { useFileUpload } from '../../hooks/useFileUpload';
import Loader from '../Loader';
import type { AudioUploadResult } from '../../types';

interface AudioUploaderProps {
  sessionId: string;
  onUploadComplete?: (result: AudioUploadResult) => void;
  onError?: (message: string) => void;
}

/**
 * AudioUploader
 *
 * Drag-and-drop + click-to-browse audio file uploader.
 * Accepted formats: WAV, MP3, FLAC (up to 25 MB / 2 min of audio).
 *
 * Emits onUploadComplete with the moderation result on success.
 */
const AudioUploader: React.FC<AudioUploaderProps> = ({
  sessionId,
  onUploadComplete,
  onError,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const {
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
  } = useFileUpload();

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onFileSelect(file);
    // Reset input so re-selecting the same file triggers onChange
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  // The result arrives through hook state; report it from the effect below.
  const handleUpload = () => upload(sessionId);

  // Latest callbacks without re-running the effect when the parent re-renders.
  const callbacks = React.useRef({ onUploadComplete, onError });
  callbacks.current = { onUploadComplete, onError };

  React.useEffect(() => {
    if (status === 'success' && result) {
      callbacks.current.onUploadComplete?.(result);
    }
    if (status === 'error' && (validationError || uploadError)) {
      callbacks.current.onError?.(validationError ?? uploadError ?? 'Upload failed.');
    }
  }, [status, result, validationError, uploadError]);

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  };

  // ─── Drop Zone ─────────────────────────────────────────────────────────────
  const dropZoneContent = () => {
    if (status === 'uploading') {
      return (
        <div className="flex flex-col items-center gap-4">
          <Loader size="lg" />
          <div className="w-full max-w-xs">
            <div className="mb-1 flex justify-between text-xs text-white/60">
              <span>Uploading…</span>
              <span className="tabular-nums">{progress}%</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-indigo-500 transition-all duration-150"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
          <p className="text-xs text-white/50">{selectedFile?.name}</p>
        </div>
      );
    }

    if (status === 'success') {
      return (
        <div className="flex flex-col items-center gap-3">
          <CheckCircle className="h-10 w-10 text-emerald-400" />
          <p className="text-sm font-semibold text-emerald-400">Upload Complete</p>
          <p className="text-xs text-white/50">{selectedFile?.name}</p>
          <button
            id="upload-another-button"
            onClick={reset}
            className="rounded-md border border-white/15 px-3 py-1.5 text-xs text-white/50 transition hover:border-white/30 hover:text-white/80"
          >
            Upload Another
          </button>
        </div>
      );
    }

    // A failed upload keeps the file so it can be retried as-is.
    if (selectedFile && (status === 'idle' || (status === 'error' && uploadError))) {
      const failed = status === 'error';
      return (
        <div className="flex flex-col items-center gap-3">
          <File className="h-8 w-8 text-indigo-400" />
          <div className="text-center">
            <p className="text-sm font-semibold text-white">{selectedFile.name}</p>
            <p className="text-xs text-white/50">{formatFileSize(selectedFile.size)}</p>
          </div>
          <div className="flex items-center gap-2">
            <button
              id="start-upload-button"
              onClick={() => void handleUpload()}
              className="flex items-center gap-1.5 rounded-md bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500"
            >
              <Upload className="h-3.5 w-3.5" />
              {failed ? 'Retry Analysis' : 'Analyze File'}
            </button>
            <button
              onClick={reset}
              aria-label="Remove selected file"
              className="flex h-8 w-8 items-center justify-center rounded-md border border-white/10 text-white/50 transition hover:border-white/20 hover:text-white/60"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      );
    }

    // Default — idle / no file selected
    return (
      <div className="flex flex-col items-center gap-3">
        <div
          className={`flex h-14 w-14 items-center justify-center rounded-xl border-2 transition-colors ${
            isDragOver
              ? 'border-indigo-500/60 bg-indigo-500/10'
              : 'border-white/10 bg-white/3'
          }`}
        >
          <Upload
            className={`h-6 w-6 transition-colors ${
              isDragOver ? 'text-indigo-400' : 'text-white/50'
            }`}
          />
        </div>
        <div className="text-center">
          <p className="text-sm font-medium text-white/70">
            {isDragOver ? 'Drop to analyze' : 'Drag & drop an audio file'}
          </p>
          <p className="mt-0.5 text-xs text-white/50">WAV, MP3, FLAC — up to 25 MB, 2 min</p>
        </div>
        <button
          id="browse-file-button"
          onClick={() => fileInputRef.current?.click()}
          className="rounded-md border border-white/15 px-3 py-1.5 text-xs font-medium text-white/50 transition hover:border-white/30 hover:text-white/80"
        >
          Browse Files
        </button>
      </div>
    );
  };

  const error = validationError ?? uploadError;

  return (
    <div className="flex flex-col gap-3">
      {/* Hidden file input */}
      <input
        ref={fileInputRef}
        id="audio-file-input"
        type="file"
        accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac"
        onChange={handleFileInputChange}
        className="sr-only"
        aria-label="Select audio file"
      />

      {/* Drop zone */}
      <div
        id="audio-drop-zone"
        onDragEnter={onDragEnter}
        onDragLeave={onDragLeave}
        onDragOver={onDragOver}
        onDrop={onDrop}
        role="region"
        aria-label="Audio file drop zone"
        className={`flex min-h-52 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 transition-all duration-200 ${
          isDragOver
            ? 'border-indigo-500/50 bg-indigo-500/5'
            : status === 'error'
              ? 'border-red-500/30 bg-red-950/10'
              : status === 'success'
                ? 'border-emerald-500/30 bg-emerald-950/10'
                : 'border-white/10 bg-white/2 hover:border-white/20 hover:bg-white/3'
        }`}
        onClick={() => {
          if ((status === 'idle' || status === 'error') && !selectedFile) {
            fileInputRef.current?.click();
          }
        }}
      >
        {dropZoneContent()}
      </div>

      {/* Error message */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-red-500/20 bg-red-950/30 px-4 py-3"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
          <p className="text-xs text-red-300">{error}</p>
        </div>
      )}
    </div>
  );
};

export default AudioUploader;
