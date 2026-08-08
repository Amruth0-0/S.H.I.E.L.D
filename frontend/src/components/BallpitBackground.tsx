import Ballpit from './Ballpit';

export default function BallpitBackground() {
  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        overflow: 'hidden',
        pointerEvents: 'none',
        zIndex: 0,
      }}
    >
      {/* Canvas at low opacity so balls recede into background */}
      <div style={{ position: 'absolute', inset: 0, opacity: 0.28 }}>
        <Ballpit
          count={80}
          gravity={0.5}
          friction={0.9975}
          wallBounce={0.9}
          followCursor
          colors={[0x6366f1, 0x8b5cf6, 0x3b82f6, 0x06b6d4]}
          ambientColor={0xffffff}
          ambientIntensity={0.4}
          lightIntensity={80}
          minSize={0.2}
          maxSize={0.6}
          className="w-full h-full"
        />
      </div>

      {/* Dark gradient overlay — strongest at edges/top, lightest centre */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background:
            'radial-gradient(ellipse 80% 60% at 50% 50%, transparent 10%, rgba(3,3,12,0.55) 70%, rgba(3,3,12,0.85) 100%)',
        }}
      />
    </div>
  );
}