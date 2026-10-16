/**
 * ProtectedRoute.tsx
 * ──────────────────
 * Route guard that redirects unauthenticated users to /login.
 * Renders a full-screen loader while the auth bootstrap is in progress.
 * Demo Mode needs no account (the expo fallback when no backend is up):
 * pages that need saved data wrap themselves in <RequiresAccount>.
 */

import React from 'react';
import { Navigate, Outlet, useLocation } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { useDemoContext } from '../../context/DemoContext';
import { Shield } from 'lucide-react';

const ProtectedRoute: React.FC = () => {
  const { status } = useAuth();
  const { isDemoMode } = useDemoContext();
  const location = useLocation();

  if (isDemoMode && status !== 'authenticated') return <Outlet />;

  if (status === 'loading') {
    return (
      <div className="flex h-screen flex-col items-center justify-center gap-4 bg-black">
        <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-600">
          <Shield className="h-5 w-5 text-white" />
        </div>
        <p className="text-xs font-medium tracking-widest text-white/50 animate-pulse">
          AUTHENTICATING…
        </p>
      </div>
    );
  }

  if (status === 'unauthenticated') {
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  return <Outlet />;
};

export default ProtectedRoute;
