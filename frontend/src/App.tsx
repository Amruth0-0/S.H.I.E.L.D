import React from 'react';
import { BrowserRouter } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { DemoProvider } from './context/DemoContext';
import { SessionProvider } from './context/SessionContext';
import { ModerationProvider } from './context/ModerationContext';
import { AudioStreamProvider } from './context/AudioStreamContext';
import AppRoutes from './routes';

const App: React.FC = () => {
  return (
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
  );
};

export default App;
