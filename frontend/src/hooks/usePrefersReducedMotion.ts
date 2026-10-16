import { useSyncExternalStore } from 'react';

const QUERY = '(prefers-reduced-motion: reduce)';

function subscribe(onChange: () => void) {
  if (typeof window === 'undefined' || !window.matchMedia) return () => undefined;
  const mq = window.matchMedia(QUERY);
  mq.addEventListener('change', onChange);
  return () => mq.removeEventListener('change', onChange);
}

const get = () => typeof window !== 'undefined' && !!window.matchMedia?.(QUERY).matches;

/** True when the OS asks for less motion (CSS can't stop JS-driven animation, e.g. charts). */
export function usePrefersReducedMotion(): boolean {
  return useSyncExternalStore(subscribe, get, () => false);
}
