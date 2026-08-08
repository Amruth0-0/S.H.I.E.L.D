import React from 'react';
import type { ModerationEvent } from '../../types';
import ModerationCard from '../ModerationCard';
import { Activity } from 'lucide-react';

interface ModerationTimelineProps {
  events: ModerationEvent[];
  emptyMessage?: string;
}

const ModerationTimeline: React.FC<ModerationTimelineProps> = ({
  events,
  emptyMessage = 'No moderation events yet. Start a session to begin monitoring.',
}) => {
  if (events.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 py-16 text-center">
        <div className="rounded-full bg-slate-800 p-4">
          <Activity className="h-6 w-6 text-slate-500" />
        </div>
        <p className="max-w-xs text-sm text-slate-500">{emptyMessage}</p>
      </div>
    );
  }

  return (
    <ol
      aria-label="Moderation event timeline"
      className="flex flex-col gap-3"
    >
      {events.map((event) => (
        <li key={event.id}>
          <ModerationCard event={event} />
        </li>
      ))}
    </ol>
  );
};

export default ModerationTimeline;
