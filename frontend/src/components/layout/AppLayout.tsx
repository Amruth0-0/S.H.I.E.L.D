import React from 'react';
import { Outlet } from 'react-router-dom';
import Navbar from './Navbar';

/**
 * AppLayout
 *
 * Root layout wrapping all authenticated pages.
 * The data-overlay attribute is set by the OverlayToggle component
 * (via direct DOM manipulation on the root element) so CSS rules can
 * target [data-overlay="true"] without React re-renders.
 */
const AppLayout: React.FC = () => {
  return (
    <div
      id="app-root"
      className="flex h-screen flex-col overflow-hidden bg-black text-white"
      data-overlay="false"
      aria-label="S.H.I.E.L.D. application"
    >
      <Navbar />
      <main
        id="main-content"
        className="flex-1 overflow-y-auto"
        aria-label="Page content"
      >
        <Outlet />
      </main>
    </div>
  );
};

export default AppLayout;
