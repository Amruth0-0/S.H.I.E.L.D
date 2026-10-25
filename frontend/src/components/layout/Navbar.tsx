import React, { useState, useRef, useEffect } from 'react';
import { NavLink, Link, useNavigate } from 'react-router-dom';
import {
  Terminal, BarChart2, History, Settings, Upload,
  FlaskConical, X, LayoutDashboard, LogOut, User, ChevronDown, ClipboardCheck,
} from 'lucide-react';
import BrandLogo from '../BrandLogo';
import OverlayToggle from '../OverlayToggle';
import ConnectionStatusIndicator from '../ConnectionStatus';
import { useHealthCheck } from '../../hooks/useHealthCheck';
import { useWebSocket } from '../../hooks/useWebSocket';
import { useDemoContext } from '../../context/DemoContext';
import { useAuth } from '../../context/AuthContext';

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
  /** Needs a signed-in account (saved data); hidden in a guest demo. */
  account?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/console',   label: 'Live Console', icon: <Terminal        className="h-3.5 w-3.5" /> },
  { to: '/dashboard', label: 'Dashboard',    icon: <LayoutDashboard className="h-3.5 w-3.5" /> },
  { to: '/upload',    label: 'Upload',       icon: <Upload          className="h-3.5 w-3.5" /> },
  { to: '/history',   label: 'History',      icon: <History         className="h-3.5 w-3.5" /> },
  { to: '/analytics', label: 'Analytics',    icon: <BarChart2       className="h-3.5 w-3.5" /> },
  { to: '/review',    label: 'Review',       icon: <ClipboardCheck  className="h-3.5 w-3.5" />, account: true },
  { to: '/settings',  label: 'Settings',     icon: <Settings        className="h-3.5 w-3.5" /> },
];

// ── User menu ─────────────────────────────────────────────────────────────────

function UserMenu() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const handleClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    // Escape closes the menu and returns focus to its button.
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && open) {
        setOpen(false);
        buttonRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', handleClick);
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handleClick);
      document.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  const handleLogout = () => {
    setOpen(false);
    logout();
    navigate('/login');
  };

  if (!user) return null;

  return (
    <div ref={ref} className="relative">
      <button
        id="user-menu-button"
        ref={buttonRef}
        onClick={() => setOpen((v) => !v)}
        aria-label="User menu"
        aria-haspopup="menu"
        aria-expanded={open}
        className="flex items-center gap-1.5 rounded-md border border-white/10 bg-white/4 px-2.5 py-1.5 text-xs text-white/60 transition hover:border-white/20 hover:text-white/80"
      >
        <User className="h-3 w-3" />
        <span className="max-w-[80px] truncate font-medium">{user.username}</span>
        <ChevronDown className={`h-3 w-3 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div
          id="user-menu-dropdown"
          className="absolute right-0 top-full z-50 mt-1 min-w-[160px] rounded-lg border border-white/10 bg-[#0d0d0d] py-1 shadow-2xl"
          role="menu"
        >
          <div className="border-b border-white/6 px-3 py-2">
            <p className="text-xs font-semibold text-white">{user.username}</p>
            <p className="text-[10px] font-medium uppercase tracking-wider text-white/50">{user.role}</p>
          </div>
          <button
            id="logout-button"
            role="menuitem"
            onClick={handleLogout}
            className="flex w-full items-center gap-2 px-3 py-2 text-xs text-white/50 transition hover:bg-white/5 hover:text-red-400"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out
          </button>
        </div>
      )}
    </div>
  );
}

// ── Navbar ────────────────────────────────────────────────────────────────────

const Navbar: React.FC = () => {
  const { isOnline, latencyMs, isChecking, modelsReady } = useHealthCheck();
  const modelsDown = isOnline && modelsReady === false;
  const { isDemoMode, stopDemo } = useDemoContext();
  const { connectionStatus: wsStatus } = useWebSocket();
  const { status: authStatus } = useAuth();
  const navigate = useNavigate();

  const handleExitDemo = () => {
    stopDemo();
    navigate('/');
  };

  return (
    <header className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-white/8 bg-black px-5">
      {/* Brand */}
      <Link
        to="/"
        className="flex items-center gap-2 text-white no-underline"
        aria-label="S.H.I.E.L.D. home"
      >
        <BrandLogo size="sm" className="rounded-md" />
        <span className="text-sm font-black tracking-widest text-white">S.H.I.E.L.D.</span>
        <span className="hidden text-xs text-white/50 xl:inline">v0.1</span>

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
          {NAV_ITEMS.filter((item) => !item.account || authStatus === 'authenticated').map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                title={item.label}
                className={({ isActive }) =>
                  `flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors duration-150 ${
                    isActive
                      ? 'bg-indigo-600 text-white'
                      : 'text-white/60 hover:bg-white/6 hover:text-white/80'
                  }`
                }
              >
                {item.icon}
                {/* Icons only below 1280 px: the full bar is ~1060 px wide (window minimum 900). */}
                <span className="sr-only xl:not-sr-only">{item.label}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {/* Right side */}
      <div className="flex items-center gap-2">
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

        {!isDemoMode && <ConnectionStatusIndicator status={wsStatus} />}

        {/* Backend health */}
        <div
          title={
            isDemoMode
              ? 'Demo mode — no backend required'
              : isChecking
                ? 'Checking backend…'
                : modelsDown
                  ? 'Backend online, but its models are not loaded'
                  : isOnline
                    ? `Backend online${latencyMs != null ? ` · ${latencyMs}ms` : ''}`
                    : 'Backend unreachable'
          }
          aria-label={
            isDemoMode
              ? 'Demo mode active'
              : modelsDown
                ? 'Backend online, models not loaded'
                : isOnline
                  ? 'Backend online'
                  : 'Backend offline'
          }
          role="img"
          className="flex items-center gap-1.5"
        >
          <span
            className={`h-2 w-2 rounded-full transition-colors ${
              isDemoMode
                ? 'status-dot-live bg-indigo-400'
                : isChecking
                  ? 'animate-pulse bg-white/20'
                  : modelsDown
                    ? 'bg-amber-400'
                    : isOnline
                      ? 'status-dot-live bg-emerald-400'
                      : 'bg-red-500'
            }`}
            aria-hidden="true"
          />
          {latencyMs != null && isOnline && !isDemoMode && (
            <span className="hidden text-xs tabular-nums text-white/50 lg:block">{latencyMs}ms</span>
          )}
          {isDemoMode && (
            <span className="hidden text-xs tabular-nums text-indigo-400/50 lg:block">demo</span>
          )}
        </div>

        <OverlayToggle />

        {/* User menu — only when authenticated; a guest demo gets "Sign in" */}
        {authStatus === 'authenticated' ? (
          <UserMenu />
        ) : (
          <Link
            to="/login"
            className="rounded-md border border-white/10 px-2.5 py-1 text-xs font-medium text-white/70 transition hover:border-white/25 hover:text-white"
          >
            Sign in
          </Link>
        )}
      </div>
    </header>
  );
};

export default Navbar;
