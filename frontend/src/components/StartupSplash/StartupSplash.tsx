import React, { useState, useEffect, useRef, useCallback } from 'react';
import BrandLogo from '../BrandLogo';

/** Duration of the full splash experience in milliseconds. */
const SPLASH_DURATION_MS = 30_000;

/** Duration of the fade-out transition in milliseconds. */
const FADE_OUT_MS = 500;

/** Rotating status messages shown during loading. */
const STATUS_MESSAGES = [
  'Initializing security modules...',
  'Preparing audio pipeline...',
  'Loading detection engine...',
  'Calibrating emotion classifiers...',
  'Establishing secure environment...',
  'Verifying system integrity...',
  'Ready to launch.',
];

interface StartupSplashProps {
  /** Called when the splash is fully finished (after fade-out). */
  onComplete: () => void;
}

/**
 * StartupSplash
 *
 * A polished full-screen loading screen displayed on application startup.
 * Shows the S.H.I.E.L.D. logo with an entrance animation, a progress bar
 * that fills over exactly 30 seconds, rotating status messages, and a
 * smooth fade-out transition to the main application.
 *
 * Progress is calculated from monotonic elapsed time (performance.now)
 * via requestAnimationFrame to avoid drift and double-timer issues.
 */
const StartupSplash: React.FC<StartupSplashProps> = ({ onComplete }) => {
  const [progress, setProgress] = useState(0);
  const [messageIndex, setMessageIndex] = useState(0);
  const [isFadingOut, setIsFadingOut] = useState(false);

  // Refs to avoid stale closures and ensure cleanup
  const rafIdRef = useRef<number | null>(null);
  const startTimeRef = useRef<number | null>(null);
  const completedRef = useRef(false);
  const messageTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Check for reduced motion preference
  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const handleComplete = useCallback(() => {
    if (completedRef.current) return;
    completedRef.current = true;
    onComplete();
  }, [onComplete]);

  // ── Main progress loop (rAF-driven, monotonic) ───────────────────────────
  useEffect(() => {
    startTimeRef.current = performance.now();

    const tick = (now: number) => {
      if (completedRef.current) return;

      const elapsed = now - (startTimeRef.current ?? now);
      const pct = Math.min((elapsed / SPLASH_DURATION_MS) * 100, 100);
      setProgress(pct);

      if (pct >= 100) {
        // Begin fade-out
        setIsFadingOut(true);
        const fadeTimer = setTimeout(() => {
          handleComplete();
        }, FADE_OUT_MS);

        // Capture for cleanup
        rafIdRef.current = null;
        return () => clearTimeout(fadeTimer);
      }

      rafIdRef.current = requestAnimationFrame(tick);
    };

    rafIdRef.current = requestAnimationFrame(tick);

    return () => {
      if (rafIdRef.current != null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, [handleComplete]);

  // ── Fade-out completion timeout (separate from rAF to guarantee cleanup) ──
  useEffect(() => {
    if (!isFadingOut) return;
    const timer = setTimeout(handleComplete, FADE_OUT_MS);
    return () => clearTimeout(timer);
  }, [isFadingOut, handleComplete]);

  // ── Rotating status messages ─────────────────────────────────────────────
  useEffect(() => {
    const interval = SPLASH_DURATION_MS / STATUS_MESSAGES.length;

    messageTimerRef.current = setInterval(() => {
      setMessageIndex((prev) => {
        const next = prev + 1;
        return next < STATUS_MESSAGES.length ? next : prev;
      });
    }, interval);

    return () => {
      if (messageTimerRef.current != null) {
        clearInterval(messageTimerRef.current);
        messageTimerRef.current = null;
      }
    };
  }, []);

  const roundedProgress = Math.round(progress);

  return (
    <div
      className={`splash-screen ${isFadingOut ? 'splash-fade-out' : ''}`}
      role="status"
      aria-label={`Loading S.H.I.E.L.D. — ${roundedProgress}%`}
      aria-live="polite"
    >
      {/* Centered content group */}
      <div className="splash-content">
        {/* Logo with entrance animation */}
        <div
          className={`splash-logo ${prefersReducedMotion ? '' : 'splash-logo-animate'}`}
        >
          <BrandLogo size="xl" className="splash-logo-img" />
        </div>

        {/* Title */}
        <h1 className="splash-title">S.H.I.E.L.D.</h1>

        {/* Tagline */}
        <p className="splash-tagline">Initializing Secure Environment...</p>

        {/* Status message */}
        <p className="splash-status" aria-live="polite">
          {STATUS_MESSAGES[messageIndex]}
        </p>

        {/* Progress bar */}
        <div className="splash-progress-track" role="progressbar" aria-valuenow={roundedProgress} aria-valuemin={0} aria-valuemax={100}>
          <div
            className="splash-progress-fill"
            style={{ width: `${progress}%` }}
          />
        </div>

        {/* Percentage */}
        <span className="splash-percentage">{roundedProgress}%</span>
      </div>
    </div>
  );
};

export default StartupSplash;
