import React from 'react';

type BrandLogoSize = 'sm' | 'md' | 'lg' | 'xl';

interface BrandLogoProps {
  /** Preset size: sm (28px), md (36px), lg (80px), xl (120px) */
  size?: BrandLogoSize;
  /** Additional CSS classes */
  className?: string;
}

const SIZE_MAP: Record<BrandLogoSize, number> = {
  sm: 28,
  md: 36,
  lg: 80,
  xl: 120,
};

/**
 * BrandLogo
 *
 * Renders the S.H.I.E.L.D. logo from `/SmallSquareLogoJpg.jpg`.
 * Used in the Navbar (sm/md) and the StartupSplash (lg/xl).
 */
const BrandLogo: React.FC<BrandLogoProps> = ({ size = 'sm', className = '' }) => {
  const px = SIZE_MAP[size];

  return (
    <img
      src="/SmallSquareLogoJpg.jpg"
      alt="S.H.I.E.L.D. Logo"
      width={px}
      height={px}
      style={{ objectFit: 'contain' }}
      className={`rounded ${className}`}
      draggable={false}
      onError={(e) => {
        if (import.meta.env.DEV) {
          console.warn('[BrandLogo] Logo asset not found at /SmallSquareLogoJpg.jpg');
        }
        // Hide broken image icon
        (e.currentTarget as HTMLImageElement).style.display = 'none';
      }}
    />
  );
};

export default BrandLogo;
