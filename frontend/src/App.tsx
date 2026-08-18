import React from 'react';
import { BrowserRouter } from 'react-router-dom';
import { DemoProvider } from './context/DemoContext';
import { SessionProvider } from './context/SessionContext';
import { ModerationProvider } from './context/ModerationContext';
import AppRoutes from './routes';

const App: React.FC = () => {
  return (
    <BrowserRouter>
      <DemoProvider>
        <SessionProvider>
          <ModerationProvider>
            <AppRoutes />
          </ModerationProvider>
        </SessionProvider>
      </DemoProvider>
    </BrowserRouter>
  );
};

export default App;
