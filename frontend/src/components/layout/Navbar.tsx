import React from 'react';
import { NavLink, Link } from 'react-router-dom';
import { Shield, Terminal, BarChart2, FolderOpen, Settings, Upload } from 'lucide-react';
import OverlayToggle from '../OverlayToggle';
import { useHealthCheck } from '../../hooks/useHealthCheck';

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/console', label: 'Live Console', icon: <Terminal className="h-3.5 w-3.5" /> },
  { to: '/upload',  label: 'Upload',       icon: <Upload   className="h-3.5 w-3.5" /> },
  { to: '/analytics', label: 'Analytics',  icon: <BarChart2 className="h-3.5 w-3.5" /> },
  { to: '/sessions',  label: 'Sessions',   icon: <FolderOpen className="h-3.5 w-3.5" /> },
  { to: '/settings',  label: 'Settings',   icon: <Settings className="h-3.5 w-3.5" /> },
];

const Navbar: React.FC = () => {
  const { isOnline, latencyMs, isChecking } = useHealthCheck();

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

      {/* Right side — health indicator + overlay toggle */}
      <div className="flex items-center gap-2">
        {/* Backend health dot */}
        <div
          title={
            isChecking
              ? 'Checking backend…'
              : isOnline
                ? `Backend online${latencyMs != null ? ` · ${latencyMs}ms` : ''}`
                : 'Backend unreachable'
          }
          aria-label={isOnline ? 'Backend online' : 'Backend offline'}
          className="flex items-center gap-1.5"
        >
          <span
            className={`h-2 w-2 rounded-full transition-colors ${
              isChecking
                ? 'animate-pulse bg-white/20'
                : isOnline
                  ? 'status-dot-live bg-emerald-400'
                  : 'bg-red-500'
            }`}
            aria-hidden="true"
          />
          {latencyMs != null && isOnline && (
            <span className="hidden text-xs tabular-nums text-white/20 lg:block">
              {latencyMs}ms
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
