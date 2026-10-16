import React from 'react';
import { FlaskConical } from 'lucide-react';
import { useDemoContext } from '../../context/DemoContext';

/**
 * On pages with saved data (History, Analytics): in Demo Mode, say that the
 * scripted demo is not saved, so the real sessions shown are not mistaken
 * for the demo's.
 */
const DemoDataNote: React.FC = () => {
  const { isDemoMode } = useDemoContext();
  if (!isDemoMode) return null;
  return (
    <div className="flex items-center gap-2 border-b border-indigo-500/20 bg-indigo-950/30 px-8 py-2 text-xs text-indigo-200">
      <FlaskConical className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      Demo Mode is on. Demo events are not saved; this page shows your real, saved sessions.
    </div>
  );
};

export default DemoDataNote;
