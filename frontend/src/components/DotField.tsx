import { useEffect, useRef, useId } from 'react';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
interface Dot {
  ax: number; ay: number;
  sx: number; sy: number;
  vx: number; vy: number;
  x: number;  y: number;
}

export interface DotFieldProps {
  dotRadius?:     number;
  dotSpacing?:    number;
  cursorRadius?:  number;
  cursorForce?:   number;
  bulgeOnly?:     boolean;
  bulgeStrength?: number;
  glowRadius?:    number;
  sparkle?:       boolean;
  waveAmplitude?: number;
  gradientFrom?:  string;
  gradientTo?:    string;
  glowColor?:     string;
  className?:     string;
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------
const DotField: React.FC<DotFieldProps> = ({
  dotRadius     = 1.5,
  dotSpacing    = 14,
  cursorRadius  = 500,
  cursorForce   = 0.1,
  bulgeOnly     = true,
  bulgeStrength = 67,
  glowRadius    = 160,
  sparkle       = false,
  waveAmplitude = 0,
  gradientFrom  = 'rgba(124, 255, 103, 0.35)',
  gradientTo    = 'rgba(160, 255, 188, 0.25)',
  glowColor     = '#14110E',
  className     = '',
}) => {
  const uid       = useId().replace(/:/g, '');
  const glowId    = `dot-field-glow-${uid}`;
  const rootRef   = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const glowRef   = useRef<SVGCircleElement>(null);

  // Keep latest prop values accessible inside the rAF loop without re-creating it
  const propsRef = useRef({
    dotRadius, dotSpacing, cursorRadius, cursorForce,
    bulgeOnly, bulgeStrength, glowRadius, sparkle,
    waveAmplitude, gradientFrom, gradientTo, glowColor,
  });
  useEffect(() => {
    propsRef.current = {
      dotRadius, dotSpacing, cursorRadius, cursorForce,
      bulgeOnly, bulgeStrength, glowRadius, sparkle,
      waveAmplitude, gradientFrom, gradientTo, glowColor,
    };
  });

  useEffect(() => {
    const root   = rootRef.current;
    const canvas = canvasRef.current;
    const glow   = glowRef.current;
    if (!root || !canvas) return;

    const ctx = canvas.getContext('2d', { alpha: true });
    if (!ctx) return;

    const TWO_PI = Math.PI * 2;
    const dpr    = Math.min(window.devicePixelRatio || 1, 2);

    let dots: Dot[] = [];
    let size = { w: 0, h: 0, offsetX: 0, offsetY: 0 };
    let glowOpacity = 0;
    let engagement  = 0;
    let frameCount  = 0;
    let raf         = 0;
    let resizeTimer = 0;
    let speedTimer  = 0;

    const mouse = { x: -9999, y: -9999, prevX: -9999, prevY: -9999, speed: 0 };

    // -----------------------------------------------------------------------
    // Build dot grid
    // -----------------------------------------------------------------------
    function buildDots(w: number, h: number) {
      const p    = propsRef.current;
      const step = p.dotRadius + p.dotSpacing;
      const cols = Math.floor(w / step);
      const rows = Math.floor(h / step);
      const padX = (w % step) / 2;
      const padY = (h % step) / 2;
      const next: Dot[] = new Array(rows * cols);
      let idx = 0;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ax = padX + c * step + step / 2;
          const ay = padY + r * step + step / 2;
          next[idx++] = { ax, ay, sx: ax, sy: ay, vx: 0, vy: 0, x: ax, y: ay };
        }
      }
      dots = next;
    }

    // -----------------------------------------------------------------------
    // Resize
    // -----------------------------------------------------------------------
    function doResize() {
      const rect = root!.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      canvas!.width  = w * dpr;
      canvas!.height = h * dpr;
      canvas!.style.width  = `${w}px`;
      canvas!.style.height = `${h}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
      size = { w, h, offsetX: rect.left + window.scrollX, offsetY: rect.top + window.scrollY };
      buildDots(w, h);
    }

    function onResize() {
      clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(doResize, 100);
    }

    // -----------------------------------------------------------------------
    // Mouse tracking
    // -----------------------------------------------------------------------
    function onMouseMove(e: MouseEvent) {
      mouse.x = e.pageX - size.offsetX;
      mouse.y = e.pageY - size.offsetY;
    }

    function updateMouseSpeed() {
      const dx   = mouse.prevX - mouse.x;
      const dy   = mouse.prevY - mouse.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      mouse.speed += (dist - mouse.speed) * 0.5;
      if (mouse.speed < 0.001) mouse.speed = 0;
      mouse.prevX = mouse.x;
      mouse.prevY = mouse.y;
    }

    // -----------------------------------------------------------------------
    // Animation loop
    // -----------------------------------------------------------------------
    function tick() {
      const p = propsRef.current;
      frameCount++;
      const { w, h } = size;
      const t = frameCount * 0.02;

      const targetEngage = Math.min(mouse.speed / 5, 1);
      engagement  += (targetEngage - engagement) * 0.06;
      if (engagement < 0.001) engagement = 0;
      glowOpacity += (engagement - glowOpacity) * 0.08;

      if (glow) {
        glow.setAttribute('cx', String(mouse.x));
        glow.setAttribute('cy', String(mouse.y));
        glow.style.opacity = String(glowOpacity);
      }

      ctx!.clearRect(0, 0, w, h);

      const grad = ctx!.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, p.gradientFrom);
      grad.addColorStop(1, p.gradientTo);
      ctx!.fillStyle = grad;

      const crSq = p.cursorRadius * p.cursorRadius;
      const rad  = p.dotRadius / 2;

      ctx!.beginPath();

      for (let i = 0; i < dots.length; i++) {
        const d  = dots[i];
        const dx = mouse.x - d.ax;
        const dy = mouse.y - d.ay;
        const dSq = dx * dx + dy * dy;

        if (dSq < crSq && engagement > 0.01) {
          const dist  = Math.sqrt(dSq);
          const angle = Math.atan2(dy, dx);

          if (p.bulgeOnly) {
            const falloff = 1 - dist / p.cursorRadius;
            const push    = falloff * falloff * p.bulgeStrength * engagement;
            d.sx += (d.ax - Math.cos(angle) * push - d.sx) * 0.15;
            d.sy += (d.ay - Math.sin(angle) * push - d.sy) * 0.15;
          } else {
            const safeDist = Math.max(dist, 0.001);
            const move     = (500 / safeDist) * (mouse.speed * p.cursorForce);
            d.vx += Math.cos(angle) * -move;
            d.vy += Math.sin(angle) * -move;
          }
        } else if (p.bulgeOnly) {
          d.sx += (d.ax - d.sx) * 0.1;
          d.sy += (d.ay - d.sy) * 0.1;
        }

        if (!p.bulgeOnly) {
          d.vx *= 0.9; d.vy *= 0.9;
          d.x = d.ax + d.vx; d.y = d.ay + d.vy;
          d.sx += (d.x - d.sx) * 0.1;
          d.sy += (d.y - d.sy) * 0.1;
        }

        let drawX = d.sx;
        let drawY = d.sy;

        if (p.waveAmplitude > 0) {
          drawY += Math.sin(d.ax * 0.03 + t) * p.waveAmplitude;
          drawX += Math.cos(d.ay * 0.03 + t * 0.7) * p.waveAmplitude * 0.5;
        }

        if (p.sparkle) {
          const hash = ((i * 2654435761) ^ (frameCount >> 3)) >>> 0;
          const r2   = hash % 100 < 3 ? rad * 1.8 : rad;
          ctx!.moveTo(drawX + r2, drawY);
          ctx!.arc(drawX, drawY, r2, 0, TWO_PI);
        } else {
          ctx!.moveTo(drawX + rad, drawY);
          ctx!.arc(drawX, drawY, rad, 0, TWO_PI);
        }
      }

      ctx!.fill();
      raf = requestAnimationFrame(tick);
    }

    // -----------------------------------------------------------------------
    // Init
    // -----------------------------------------------------------------------
    doResize();
    window.addEventListener('resize',    onResize);
    window.addEventListener('mousemove', onMouseMove, { passive: true });
    speedTimer = window.setInterval(updateMouseSpeed, 20);
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      clearInterval(speedTimer);
      clearTimeout(resizeTimer);
      window.removeEventListener('resize',    onResize);
      window.removeEventListener('mousemove', onMouseMove);
    };
    // Run once on mount; prop changes are picked up via propsRef
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      ref={rootRef}
      className={`relative w-full h-full overflow-hidden ${className}`.trim()}
    >
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />

      <svg
        className="absolute inset-0 w-full h-full pointer-events-none"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id={glowId}>
            <stop offset="0%"   stopColor={glowColor} />
            <stop offset="100%" stopColor="transparent" />
          </radialGradient>
        </defs>
        <circle
          ref={glowRef}
          cx="-9999"
          cy="-9999"
          r={glowRadius}
          fill={`url(#${glowId})`}
          style={{ opacity: 0, willChange: 'opacity' }}
        />
      </svg>
    </div>
  );
};

export default DotField;