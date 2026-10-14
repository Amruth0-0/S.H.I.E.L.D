/**
 * RequiresAccount.tsx
 * ───────────────────
 * Pages that show saved sessions (History, Analytics, Sessions) need a signed-in
 * account. In a guest demo (no backend, no login) they explain that instead of
 * calling the API and failing.
 */

import React from 'react';
import { Link, Outlet } from 'react-router-dom';
import { Lock } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';

const RequiresAccount: React.FC = () => {
  const { status } = useAuth();
  if (status === 'authenticated') return <Outlet />;

  return (
    <div className="flex h-full flex-col items-center justify-center gap-3 px-6 py-24 text-center">
      <Lock className="h-8 w-8 text-white/50" aria-hidden="true" />
      <p className="text-sm font-semibold text-white/80">Saved sessions need an account</p>
      <p className="max-w-sm text-xs text-white/60">
        Demo Mode runs without the backend, so nothing is saved. Sign in with the backend running to see
        moderation history and analytics.
      </p>
      <Link
        to="/login"
        className="mt-2 rounded-md bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500"
      >
        Sign in
      </Link>
    </div>
  );
};

export default RequiresAccount;
