import React from 'react';
import { Bell } from 'lucide-react';
import { useWebSocket } from '../../hooks/useWebSocket';
import { useModerationContext } from '../../context/ModerationContext';
import { useSessionContext } from '../../context/SessionContext';
import ConnectionStatusIndicator from '../ConnectionStatus';

const TopBar: React.FC = () => {
  const { connectionStatus } = useWebSocket();
  const { stats } = useModerationContext();
  const { activeSession } = useSessionContext();

  return (
    <header className="flex items-center justify-between border-b border-slate-700/60 bg-slate-900/60 px-6 py-3 backdrop-blur-sm">
      {/* Left — session info */}
      <div className="flex items-center gap-3">
        {activeSession ? (
          <>
            <div className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
            <span className="text-sm text-slate-300">
              Session{' '}
              <span className="font-mono font-semibold text-slate-100">
                {activeSession.id.slice(0, 8).toUpperCase()}
              </span>
            </span>
          </>
        ) : (
          <span className="text-sm text-slate-400">No active session</span>
        )}
      </div>

      {/* Right — status indicators */}
      <div className="flex items-center gap-5">
        {/* Alert count */}
        {stats.flagged + stats.muted > 0 && (
          <div className="flex items-center gap-1.5 text-sm">
            <Bell className="h-4 w-4 text-orange-400" />
            <span className="font-semibold text-orange-400">
              {stats.flagged + stats.muted}
            </span>
            <span className="text-slate-400">alerts</span>
          </div>
        )}

        <ConnectionStatusIndicator status={connectionStatus} />
      </div>
    </header>
  );
};

export default TopBar;
