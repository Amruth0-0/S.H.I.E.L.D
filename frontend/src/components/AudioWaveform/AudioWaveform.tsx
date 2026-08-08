import React, { useEffect, useRef } from 'react';

interface AudioWaveformProps {
  isStreaming: boolean;
}

const BAR_COUNT = 32;

const AudioWaveform: React.FC<AudioWaveformProps> = ({ isStreaming }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animFrameRef = useRef<number>(0);
  const barsRef = useRef<number[]>(Array.from({ length: BAR_COUNT }, () => 0.1));

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const draw = () => {
      const { width, height } = canvas;
      ctx.clearRect(0, 0, width, height);

      const barWidth = (width / BAR_COUNT) * 0.6;
      const gap = (width / BAR_COUNT) * 0.4;

      barsRef.current = barsRef.current.map((bar) => {
        if (!isStreaming) {
          return bar * 0.85; // decay to flat
        }
        const target = Math.random() * 0.8 + 0.1;
        return bar + (target - bar) * 0.3; // smooth interpolation
      });

      barsRef.current.forEach((bar, i) => {
        const x = i * (barWidth + gap);
        const barHeight = bar * height;
        const y = (height - barHeight) / 2;

        const gradient = ctx.createLinearGradient(0, y, 0, y + barHeight);
        gradient.addColorStop(0, 'rgba(99,102,241,0.9)');
        gradient.addColorStop(1, 'rgba(168,85,247,0.9)');

        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barHeight, 2);
        ctx.fill();
      });

      animFrameRef.current = requestAnimationFrame(draw);
    };

    draw();

    return () => cancelAnimationFrame(animFrameRef.current);
  }, [isStreaming]);

  return (
    <canvas
      ref={canvasRef}
      width={200}
      height={48}
      className="w-full"
      aria-label={isStreaming ? 'Audio is streaming' : 'Audio not streaming'}
      role="img"
    />
  );
};

export default AudioWaveform;
