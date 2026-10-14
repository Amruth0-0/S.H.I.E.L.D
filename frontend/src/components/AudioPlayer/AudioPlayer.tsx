import React, { useRef, useState, useCallback, useEffect } from 'react';
import { Play, Pause, Volume2, VolumeX, SkipBack } from 'lucide-react';

interface AudioPlayerProps {
  /** URL or object URL of the audio file to play */
  src: string | null;
  /** Timestamps (in seconds) of flagged segments to highlight on the progress bar */
  flaggedSegments?: { startSec: number; endSec: number }[];
  className?: string;
}

function formatTime(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

/**
 * AudioPlayer
 *
 * Waveform-styled audio playback control for flagged audio segments.
 * Shows a progress bar with visual markers for flagged time ranges.
 * Works with any src URL including object URLs created from Blobs.
 */
const AudioPlayer: React.FC<AudioPlayerProps> = ({
  src,
  flaggedSegments = [],
  className = '',
}) => {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(1);
  const [isDragging] = useState(false);


  // Sync audio events → state
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;

    const onTimeUpdate = () => {
      if (!isDragging) setCurrentTime(audio.currentTime);
    };
    const onDurationChange = () => setDuration(audio.duration || 0);
    const onEnded = () => setIsPlaying(false);
    const onPlay = () => setIsPlaying(true);
    const onPause = () => setIsPlaying(false);

    audio.addEventListener('timeupdate', onTimeUpdate);
    audio.addEventListener('durationchange', onDurationChange);
    audio.addEventListener('ended', onEnded);
    audio.addEventListener('play', onPlay);
    audio.addEventListener('pause', onPause);
    return () => {
      audio.removeEventListener('timeupdate', onTimeUpdate);
      audio.removeEventListener('durationchange', onDurationChange);
      audio.removeEventListener('ended', onEnded);
      audio.removeEventListener('play', onPlay);
      audio.removeEventListener('pause', onPause);
    };
  }, [isDragging]);

  const togglePlay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio || !src) return;
    if (isPlaying) {
      audio.pause();
    } else {
      audio.play().catch(() => {});
    }
  }, [isPlaying, src]);

  const toggleMute = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.muted = !isMuted;
    setIsMuted(!isMuted);
  }, [isMuted]);

  const handleRestart = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = 0;
    setCurrentTime(0);
  }, []);

  const handleSeek = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    const audio = audioRef.current;
    if (!audio || !duration) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    audio.currentTime = ratio * duration;
    setCurrentTime(ratio * duration);
  }, [duration]);

  const handleVolumeChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const v = parseFloat(e.target.value);
    setVolume(v);
    if (audioRef.current) audioRef.current.volume = v;
    if (v === 0) setIsMuted(true);
    else if (isMuted) {
      setIsMuted(false);
      if (audioRef.current) audioRef.current.muted = false;
    }
  }, [isMuted]);

  const progress = duration > 0 ? (currentTime / duration) * 100 : 0;

  if (!src) {
    return (
      <div
        className={`flex items-center justify-center rounded-xl border border-white/8 bg-white/2 py-6 ${className}`}
      >
        <p className="text-xs text-white/50">No audio available</p>
      </div>
    );
  }

  return (
    <div
      className={`flex flex-col gap-3 rounded-xl border border-white/8 bg-white/3 p-4 ${className}`}
      aria-label="Audio player"
    >
      {/* Hidden audio element */}
      <audio ref={audioRef} src={src} preload="metadata" />

      {/* Progress bar with flagged segment overlays */}
      <div
        role="slider"
        aria-label="Playback position"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(progress)}
        tabIndex={0}
        className="group relative h-2 w-full cursor-pointer rounded-full bg-white/10"
        onClick={handleSeek}
        onKeyDown={(e) => {
          const audio = audioRef.current;
          if (!audio) return;
          if (e.key === 'ArrowRight') audio.currentTime = Math.min(duration, currentTime + 5);
          if (e.key === 'ArrowLeft') audio.currentTime = Math.max(0, currentTime - 5);
        }}
      >
        {/* Flagged segment markers */}
        {duration > 0 && flaggedSegments.map((seg, i) => (
          <div
            key={i}
            className="absolute top-0 h-full rounded-full bg-red-500/40"
            style={{
              left: `${(seg.startSec / duration) * 100}%`,
              width: `${((seg.endSec - seg.startSec) / duration) * 100}%`,
            }}
            title={`Flagged: ${formatTime(seg.startSec)} – ${formatTime(seg.endSec)}`}
          />
        ))}

        {/* Playback fill */}
        <div
          className="pointer-events-none absolute left-0 top-0 h-full rounded-full bg-indigo-500 transition-[width] duration-100"
          style={{ width: `${progress}%` }}
        />

        {/* Scrubber thumb */}
        <div
          className="pointer-events-none absolute top-1/2 h-3 w-3 -translate-y-1/2 rounded-full bg-white shadow-md opacity-0 transition-opacity group-hover:opacity-100"
          style={{ left: `calc(${progress}% - 6px)` }}
        />
      </div>

      {/* Time display */}
      <div className="flex items-center justify-between text-xs tabular-nums text-white/50">
        <span>{formatTime(currentTime)}</span>
        <span>{formatTime(duration)}</span>
      </div>

      {/* Controls row */}
      <div className="flex items-center gap-3">
        {/* Restart */}
        <button
          id="audio-restart-button"
          onClick={handleRestart}
          aria-label="Restart"
          className="flex h-7 w-7 items-center justify-center rounded-md text-white/50 transition hover:text-white/60"
        >
          <SkipBack className="h-3.5 w-3.5" />
        </button>

        {/* Play / Pause */}
        <button
          id="audio-play-pause-button"
          onClick={togglePlay}
          aria-label={isPlaying ? 'Pause' : 'Play'}
          className="flex h-9 w-9 items-center justify-center rounded-full bg-indigo-600 text-white shadow-lg shadow-indigo-500/30 transition hover:bg-indigo-500"
        >
          {isPlaying
            ? <Pause className="h-4 w-4" />
            : <Play className="h-4 w-4 translate-x-0.5" />}
        </button>

        {/* Mute */}
        <button
          id="audio-mute-button"
          onClick={toggleMute}
          aria-label={isMuted ? 'Unmute' : 'Mute'}
          className="flex h-7 w-7 items-center justify-center rounded-md text-white/50 transition hover:text-white/60"
        >
          {isMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
        </button>

        {/* Volume slider */}
        <input
          id="audio-volume-slider"
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={isMuted ? 0 : volume}
          onChange={handleVolumeChange}
          aria-label="Volume"
          className="h-1 w-20 cursor-pointer accent-indigo-500"
        />

        {/* Flagged count badge */}
        {flaggedSegments.length > 0 && (
          <span className="ml-auto flex items-center gap-1 rounded-md border border-red-500/20 bg-red-950/20 px-2 py-0.5 text-xs text-red-400">
            <span className="h-1.5 w-1.5 rounded-full bg-red-500" aria-hidden="true" />
            {flaggedSegments.length} flagged segment{flaggedSegments.length > 1 ? 's' : ''}
          </span>
        )}
      </div>
    </div>
  );
};

export default AudioPlayer;
