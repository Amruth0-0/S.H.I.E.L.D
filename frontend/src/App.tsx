import React, { useState } from 'react';
import { BrowserRouter } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { DemoProvider } from './context/DemoContext';
import { SessionProvider } from './context/SessionContext';
import { ModerationProvider } from './context/ModerationContext';
import { AudioStreamProvider } from './context/AudioStreamContext';
import StartupSplash from './components/StartupSplash';
import AppRoutes from './routes';

const App: React.FC = () => {
  const [showSplash, setShowSplash] = useState(true);

  return (
    <>
      {/* Splash overlay — fixed on top, fades out when complete */}
      {showSplash && (
        <StartupSplash onComplete={() => setShowSplash(false)} />
      )}

      {/*
        The app tree is always mounted so providers initialize immediately
        and no state is lost when the splash finishes.
        The app-fade-in class gives a subtle entrance once the splash is done.
      */}
      <div className={showSplash ? '' : 'app-fade-in'} style={showSplash ? { visibility: 'hidden' } : undefined}>
        <BrowserRouter>
          {/* AuthProvider must wrap everything so Navbar and ProtectedRoute can access auth state */}
          <AuthProvider>
            <DemoProvider>
              <SessionProvider>
                <ModerationProvider>
                  <AudioStreamProvider>
                    <AppRoutes />
                  </AudioStreamProvider>
                </ModerationProvider>
              </SessionProvider>
            </DemoProvider>
          </AuthProvider>
        </BrowserRouter>
      </div>
    </>
  );
};

export default App;
