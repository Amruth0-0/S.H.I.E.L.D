import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  FolderOpen,
  BarChart3,
  Shield,
} from 'lucide-react';

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Dashboard', icon: <LayoutDashboard className="h-4.5 w-4.5" /> },
  { to: '/sessions', label: 'Sessions', icon: <FolderOpen className="h-4.5 w-4.5" /> },
  { to: '/analytics', label: 'Analytics', icon: <BarChart3 className="h-4.5 w-4.5" /> },
];

const Sidebar: React.FC = () => {
  return (
    <aside className="flex h-full w-56 flex-col border-r border-slate-700/60 bg-slate-900/80 backdrop-blur-sm">
      {/* Logo */}
      <div className="flex items-center gap-2.5 border-b border-slate-700/60 px-5 py-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600/20 ring-1 ring-indigo-500/40">
          <Shield className="h-4.5 w-4.5 text-indigo-400" />
        </div>
        <div>
          <p className="text-sm font-bold tracking-wider text-slate-100">S.H.I.E.L.D.</p>
          <p className="text-xs text-slate-400">Voice Moderation</p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4" aria-label="Main navigation">
        <ul className="flex flex-col gap-1">
          {NAV_ITEMS.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-all duration-150 ${
                    isActive
                      ? 'bg-indigo-600/20 text-indigo-300 ring-1 ring-indigo-500/30'
                      : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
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

      {/* Footer */}
      <div className="border-t border-slate-700/60 px-5 py-3">
        <p className="text-xs text-slate-400">v0.1.0-alpha</p>
      </div>
    </aside>
  );
};

export default Sidebar;
