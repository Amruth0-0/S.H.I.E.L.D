import React from 'react';
import { Outlet } from 'react-router-dom';
import Sidebar from './Sidebar';
import TopBar from './TopBar';
import DotField from '../DotField';

const DashboardLayout: React.FC = () => {
  return (
    <div className="relative flex h-screen overflow-hidden bg-slate-950 text-slate-100">
      {/* Background Effect Layer */}
      <div className="absolute inset-0 z-0 pointer-events-none opacity-40">
        <DotField
          dotRadius={1.5}
          dotSpacing={16}
          bulgeStrength={60}
          glowRadius={200}
          sparkle={false}
          waveAmplitude={0}
          cursorRadius={400}
          cursorForce={0.1}
          bulgeOnly
          gradientFrom="#6366f1"
          gradientTo="#8b5cf6"
          glowColor="#0f172a"
        />
      </div>

      {/* Main UI Layer */}
      <div className="relative z-10 flex h-full w-full">
        <Sidebar />

        <div className="flex flex-1 flex-col overflow-hidden">
          <TopBar />

          <main
            id="main-content"
            className="flex-1 overflow-y-auto p-6"
            aria-label="Page content"
          >
            <Outlet />
          </main>
        </div>
      </div>
    </div>
  );
};

export default DashboardLayout;
