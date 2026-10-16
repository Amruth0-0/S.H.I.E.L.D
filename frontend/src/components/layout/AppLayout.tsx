import React, { Suspense, useSyncExternalStore } from 'react';
import { Outlet } from 'react-router-dom';
import Navbar from './Navbar';
import OverlayView from '../OverlayView';
import { isOverlayMode, subscribeOverlayMode } from '../../services/overlayWindow';

/**
 * AppLayout
 *
 * Root layout wrapping all authenticated pages. In overlay mode (the compact
 * always-on-top window) it shows OverlayView instead of the navbar and page:
 * no page is laid out for 380×260.
 */
const AppLayout: React.FC = () => {
  const overlay = useSyncExternalStore(subscribeOverlayMode, isOverlayMode);
  if (overlay) return <OverlayView />;

  return (
    <div
      id="app-root"
      className="flex h-screen flex-col overflow-hidden bg-black text-white"
      aria-label="S.H.I.E.L.D. application"
    >
      <Navbar />
      <main
        id="main-content"
        className="flex-1 overflow-y-auto"
        aria-label="Page content"
      >
        <Suspense
          fallback={
            <p role="status" className="px-8 py-10 text-xs text-white/50">
              Loading…
            </p>
          }
        >
          <Outlet />
        </Suspense>
      </main>
    </div>
  );
};

export default AppLayout;
