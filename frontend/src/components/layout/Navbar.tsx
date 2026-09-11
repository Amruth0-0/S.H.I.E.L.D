import React from 'react';
import { NavLink, Link, useNavigate } from 'react-router-dom';
import { Shield, Terminal, BarChart2, FolderOpen, Settings, Upload, FlaskConical, X, LayoutDashboard } from 'lucide-react';
import OverlayToggle from '../OverlayToggle';
import ConnectionStatusIndicator from '../ConnectionStatus';
import { useHealthCheck } from '../../hooks/useHealthCheck';
import { useWebSocket } from '../../hooks/useWebSocket';
import { useDemoContext } from '../../context/DemoContext';

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/console',   label: 'Live Console', icon: <Terminal         className="h-3.5 w-3.5" /> },
  { to: '/dashboard', label: 'Dashboard',    icon: <LayoutDashboard  className="h-3.5 w-3.5" /> },
  { to: '/upload',    label: 'Upload',       icon: <Upload           className="h-3.5 w-3.5" /> },
  { to: '/analytics', label: 'Analytics',   icon: <BarChart2        className="h-3.5 w-3.5" /> },
  { to: '/sessions',  label: 'Sessions',    icon: <FolderOpen       className="h-3.5 w-3.5" /> },
  { to: '/settings',  label: 'Settings',    icon: <Settings         className="h-3.5 w-3.5" /> },
];

const Navbar: React.FC = () => {
  const { isOnline, latencyMs, isChecking } = useHealthCheck();
  const { isDemoMode, stopDemo } = useDemoContext();
  const { connectionStatus: wsStatus } = useWebSocket();
  const navigate = useNavigate();

  const handleExitDemo = () => {
    stopDemo();
    navigate('/');
  };

  return (
    <header className="flex h-11 shrink-0 items-center justify-between border-b border-white/8 bg-black px-5">
      {/* Brand — clicking logo returns to home/landing */}
      <Link
        to="/"
        className="flex items-center gap-2 text-white no-underline"
        aria-label="S.H.I.E.L.D. home"
      >
        <div className="flex h-6 w-6 items-center justify-center rounded bg-indigo-600">
          <Shield className="h-3.5 w-3.5 text-white" />
        </div>
        <span className="text-sm font-black tracking-widest text-white">S.H.I.E.L.D.</span>
        <span className="text-xs text-white/25">v0.1</span>
        <span className="text-xs text-white/15">·</span>
        <span className="text-xs font-medium tracking-widest text-white/35">SECOPS</span>

        {/* Demo mode badge */}
        {isDemoMode && (
          <span className="ml-1 flex items-center gap-1 rounded-full border border-indigo-500/40 bg-indigo-500/10 px-2 py-0.5 text-[10px] font-bold tracking-widest text-indigo-400">
            <FlaskConical className="h-2.5 w-2.5" />
            DEMO
          </span>
        )}
      </Link>

      {/* Navigation */}
      <nav aria-label="Main navigation">
        <ul className="flex items-center gap-0.5">
          {NAV_ITEMS.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                className={({ isActive }) =>
                  `flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors duration-150 ${
                    isActive
                      ? 'bg-indigo-600 text-white'
                      : 'text-white/45 hover:bg-white/6 hover:text-white/80'
                  }`
                }
              >
                {item.icon}
                {item.label}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {/* Right side — health indicator + demo exit + overlay toggle */}
      <div className="flex items-center gap-2">
        {/* Exit Demo button — only visible during demo mode */}
        {isDemoMode && (
          <button
            id="exit-demo-button"
            onClick={handleExitDemo}
            title="Exit demo mode"
            aria-label="Exit demo mode"
            className="flex items-center gap-1.5 rounded-md border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-xs font-semibold text-indigo-400 transition hover:border-indigo-500/50 hover:bg-indigo-500/20"
          >
            <X className="h-3 w-3" />
            Exit Demo
          </button>
        )}

        {/* WebSocket connection status */}
        {!isDemoMode && (
          <ConnectionStatusIndicator status={wsStatus} />
        )}

        {/* Backend health dot */}
        <div
          title={
            isDemoMode
              ? 'Demo mode — no backend required'
              : isChecking
                ? 'Checking backend…'
                : isOnline
                  ? `Backend online${latencyMs != null ? ` · ${latencyMs}ms` : ''}`
                  : 'Backend unreachable'
          }
          aria-label={isDemoMode ? 'Demo mode active' : isOnline ? 'Backend online' : 'Backend offline'}
          className="flex items-center gap-1.5"
        >
          <span
            className={`h-2 w-2 rounded-full transition-colors ${
              isDemoMode
                ? 'status-dot-live bg-indigo-400'
                : isChecking
                  ? 'animate-pulse bg-white/20'
                  : isOnline
                    ? 'status-dot-live bg-emerald-400'
                    : 'bg-red-500'
            }`}
            aria-hidden="true"
          />
          {latencyMs != null && isOnline && !isDemoMode && (
            <span className="hidden text-xs tabular-nums text-white/20 lg:block">
              {latencyMs}ms
            </span>
          )}
          {isDemoMode && (
            <span className="hidden text-xs tabular-nums text-indigo-400/50 lg:block">
              demo
            </span>
          )}
        </div>

        {/* Overlay mode toggle — only visible in Tauri */}
        <OverlayToggle />
      </div>
    </header>
  );
};

export default Navbar;
