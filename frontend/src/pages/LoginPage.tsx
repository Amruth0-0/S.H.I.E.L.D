/**
 * LoginPage.tsx
 * ─────────────
 * Authentication page with Login / Register toggle.
 * Matches the backend auth contract: username (not email) + password JSON body.
 */

import React, { useState } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { Shield, Eye, EyeOff, AlertCircle, Info, FlaskConical } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useDemoContext } from '../context/DemoContext';
import { ApiError } from '../services/http';

type Mode = 'login' | 'register';

// ── Error message mapping ─────────────────────────────────────────────────────

function humaniseError(err: unknown, mode: Mode): string {
  if (err instanceof ApiError) {
    if (err.status === 401) return 'Incorrect username or password.';
    if (err.status === 409) return 'That username is already taken.';
    if (err.status === 422) return err.message || 'Validation error — check your input.';
    return err.message;
  }
  if (err instanceof Error) return err.message;
  return `${mode === 'login' ? 'Login' : 'Registration'} failed. Please try again.`;
}

// ── Component ─────────────────────────────────────────────────────────────────

const LoginPage: React.FC = () => {
  const { login, register, notice } = useAuth();
  const navigate = useNavigate();
  const { startDemo } = useDemoContext();

  // No account or backend needed: a scripted conversation through the UI.
  const handleTryDemo = () => {
    startDemo();
    navigate('/console');
  };
  const location = useLocation();
  const from = (location.state as { from?: Location })?.from?.pathname ?? '/';

  const [mode, setMode] = useState<Mode>('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isPending, setIsPending] = useState(false);

  const switchMode = (next: Mode) => {
    setMode(next);
    setError(null);
    setPassword('');
    setConfirmPassword('');
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (mode === 'register') {
      if (password !== confirmPassword) {
        setError('Passwords do not match.');
        return;
      }
      if (password.length < 8) {
        setError('Password must be at least 8 characters.');
        return;
      }
      if (username.length < 3) {
        setError('Username must be at least 3 characters.');
        return;
      }
    }

    setIsPending(true);
    try {
      if (mode === 'login') {
        await login(username, password);
      } else {
        await register(username, password);
      }
      navigate(from, { replace: true });
    } catch (err) {
      setError(humaniseError(err, mode));
    } finally {
      setIsPending(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-black p-4">
      {/* Background grid */}
      <div
        className="pointer-events-none fixed inset-0 opacity-[0.03]"
        style={{
          backgroundImage:
            'linear-gradient(rgba(255,255,255,0.5) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.5) 1px, transparent 1px)',
          backgroundSize: '40px 40px',
        }}
        aria-hidden
      />

      {/* Card */}
      <div className="relative z-10 w-full max-w-sm">
        {/* Brand */}
        <div className="mb-8 flex flex-col items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-600 shadow-lg shadow-indigo-600/30">
            <Shield className="h-6 w-6 text-white" />
          </div>
          <div className="text-center">
            <h1 className="text-lg font-black tracking-widest text-white">S.H.I.E.L.D.</h1>
            <p className="mt-0.5 text-xs font-medium tracking-widest text-white/50">
              SECOPS MODERATION PLATFORM
            </p>
          </div>
        </div>

        {/* Session-expired notice */}
        {notice && (
          <div
            id="auth-notice-banner"
            role="alert"
            className="mb-4 flex items-start gap-2.5 rounded-lg border border-amber-500/20 bg-amber-500/8 px-4 py-3 text-xs text-amber-300"
          >
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            {notice}
          </div>
        )}

        {/* Glass card */}
        <div className="rounded-xl border border-white/8 bg-white/3 p-6 shadow-2xl backdrop-blur-sm">
          {/* Mode toggle */}
          <div className="mb-6 flex rounded-lg border border-white/8 p-1">
            {(['login', 'register'] as const).map((m) => (
              <button
                key={m}
                type="button"
                id={`auth-tab-${m}`}
                onClick={() => switchMode(m)}
                className={`flex-1 rounded-md py-1.5 text-xs font-semibold transition-colors ${
                  mode === m
                    ? 'bg-indigo-600 text-white shadow'
                    : 'text-white/60 hover:text-white/70'
                }`}
              >
                {m === 'login' ? 'Sign In' : 'Register'}
              </button>
            ))}
          </div>

          <form id="auth-form" onSubmit={handleSubmit} noValidate className="flex flex-col gap-4">
            {/* Username */}
            <div className="flex flex-col gap-1.5">
              <label htmlFor="auth-username" className="text-xs font-medium tracking-widest text-white/60">
                USERNAME
              </label>
              <input
                id="auth-username"
                type="text"
                autoComplete={mode === 'login' ? 'username' : 'username'}
                autoFocus
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                required
                minLength={3}
                maxLength={64}
                placeholder="your_username"
                className="w-full rounded-md border border-white/10 bg-white/5 px-3 py-2.5 text-sm text-white placeholder-white/20 outline-none transition focus:border-indigo-500/60 focus:ring-1 focus:ring-indigo-500/30"
              />
            </div>

            {/* Password */}
            <div className="flex flex-col gap-1.5">
              <label htmlFor="auth-password" className="text-xs font-medium tracking-widest text-white/60">
                PASSWORD
              </label>
              <div className="relative">
                <input
                  id="auth-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                  minLength={8}
                  placeholder="••••••••"
                  className="w-full rounded-md border border-white/10 bg-white/5 px-3 py-2.5 pr-10 text-sm text-white placeholder-white/20 outline-none transition focus:border-indigo-500/60 focus:ring-1 focus:ring-indigo-500/30"
                />
                <button
                  type="button"
                  id="toggle-password-visibility"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-white/50 hover:text-white/60"
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            {/* Confirm password (register only) */}
            {mode === 'register' && (
              <div className="flex flex-col gap-1.5">
                <label htmlFor="auth-confirm-password" className="text-xs font-medium tracking-widest text-white/60">
                  CONFIRM PASSWORD
                </label>
                <input
                  id="auth-confirm-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  required
                  minLength={8}
                  placeholder="••••••••"
                  className="w-full rounded-md border border-white/10 bg-white/5 px-3 py-2.5 text-sm text-white placeholder-white/20 outline-none transition focus:border-indigo-500/60 focus:ring-1 focus:ring-indigo-500/30"
                />
              </div>
            )}

            {/* Error */}
            {error && (
              <div
                id="auth-error-message"
                role="alert"
                className="flex items-start gap-2 rounded-lg border border-red-500/20 bg-red-500/8 px-3 py-2.5 text-xs text-red-400"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                {error}
              </div>
            )}

            {/* Submit */}
            <button
              id="auth-submit-button"
              type="submit"
              disabled={isPending}
              className="mt-1 flex w-full items-center justify-center gap-2 rounded-md bg-indigo-600 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isPending ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                  {mode === 'login' ? 'Signing in…' : 'Registering…'}
                </>
              ) : mode === 'login' ? (
                'Sign In'
              ) : (
                'Create Account'
              )}
            </button>
          </form>
        </div>

        <button
          id="try-demo-button"
          type="button"
          onClick={handleTryDemo}
          className="mt-3 flex w-full items-center justify-center gap-2 rounded-md border border-indigo-500/30 bg-indigo-500/10 py-2.5 text-sm font-semibold text-indigo-300 transition hover:border-indigo-500/50 hover:bg-indigo-500/20"
        >
          <FlaskConical className="h-4 w-4" aria-hidden="true" />
          Try the demo — no backend or account needed
        </button>

        <p className="mt-4 text-center text-xs text-white/50">
          S.H.I.E.L.D. — Smart Harmful Interaction Evaluation and Live Detection
        </p>
      </div>
    </div>
  );
};

export default LoginPage;
