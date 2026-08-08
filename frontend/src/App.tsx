import React from 'react';
import { BrowserRouter } from 'react-router-dom';
import { SessionProvider } from './context/SessionContext';
import { ModerationProvider } from './context/ModerationContext';
import AppRoutes from './routes';

const App: React.FC = () => {
  return (
    <BrowserRouter>
      <SessionProvider>
        <ModerationProvider>
          <AppRoutes />
        </ModerationProvider>
      </SessionProvider>
    </BrowserRouter>
  );
};

export default App;
