import React from 'react';
import { usePrefersReducedMotion } from '../../hooks/usePrefersReducedMotion';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import type { EmotionChartPoint } from '../../types';
import { EMOTION_COLORS, EMOTION_LABELS } from '../../utils/formatters';

interface EmotionChartProps {
  data: EmotionChartPoint[];
}

// Every SER class; each utterance is one dot at its dominant emotion's confidence.
const EMOTIONS_TO_SHOW = ['angry', 'disgust', 'fear', 'sad', 'surprise', 'happy', 'neutral'] as const;

const EmotionChart: React.FC<EmotionChartProps> = ({ data }) => {
  const reducedMotion = usePrefersReducedMotion();
  if (data.length === 0) {
    return (
      <div className="flex h-48 items-center justify-center text-sm text-slate-400">
        No emotion data yet
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
        <XAxis
          dataKey="time"
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          tickLine={false}
          axisLine={false}
        />
        <YAxis
          domain={[0, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
          tick={{ fontSize: 10, fill: '#94a3b8' }}
          tickLine={false}
          axisLine={false}
        />
        <Tooltip
          contentStyle={{
            background: '#1e293b',
            border: '1px solid rgba(148,163,184,0.2)',
            borderRadius: '0.5rem',
            fontSize: '12px',
            color: '#e2e8f0',
          }}
          formatter={(value, name) => [`${Math.round(Number(value) * 100)}% confidence`, name]}

        />
        <Legend
          wrapperStyle={{ fontSize: '11px', color: '#94a3b8', paddingTop: '8px' }}
        />
        {EMOTIONS_TO_SHOW.map((emotion) => (
          // Dots only: there is no emotion "between" two utterances, so no line
          // (a smoothed line drew peaks and dips that never happened).
          <Line
            isAnimationActive={!reducedMotion}
            key={emotion}
            dataKey={emotion}
            name={EMOTION_LABELS[emotion]}
            stroke="none"
            dot={{ r: 4, fill: EMOTION_COLORS[emotion], strokeWidth: 0 }}
            activeDot={{ r: 5 }}
            connectNulls={false}
            legendType="circle"
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
};

export default EmotionChart;
