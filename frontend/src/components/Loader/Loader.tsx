import React from 'react';
import { Loader2 } from 'lucide-react';

type LoaderSize = 'sm' | 'md' | 'lg';

interface LoaderProps {
  size?: LoaderSize;
  label?: string;
  className?: string;
}

const SIZE_CLASSES: Record<LoaderSize, string> = {
  sm: 'h-4 w-4',
  md: 'h-6 w-6',
  lg: 'h-8 w-8',
};

/**
 * Loader
 *
 * Reusable spinning indicator with an optional descriptive label.
 * Used across all loading states in the application.
 */
const Loader: React.FC<LoaderProps> = ({ size = 'md', label, className = '' }) => {
  return (
    <div
      role="status"
      aria-label={label ?? 'Loading'}
      className={`flex items-center gap-2 ${className}`}
    >
      <Loader2
        className={`animate-spin text-indigo-400 ${SIZE_CLASSES[size]}`}
        aria-hidden="true"
      />
      {label && (
        <span className="text-sm text-white/50">{label}</span>
      )}
    </div>
  );
};

export default Loader;
