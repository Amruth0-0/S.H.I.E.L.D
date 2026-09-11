import React from 'react';
import { Routes, Route } from 'react-router-dom';
import AppLayout from './components/layout/AppLayout';
import HomePage from './pages/HomePage';
import ConsolePage from './pages/ConsolePage';
import DashboardPage from './pages/DashboardPage';
import UploadPage from './pages/UploadPage';
import SessionsPage from './pages/SessionsPage';
import SessionDetailPage from './pages/SessionDetailPage';
import AnalyticsPage from './pages/AnalyticsPage';
import SettingsPage from './pages/SettingsPage';
import NotFoundPage from './pages/NotFoundPage';

const AppRoutes: React.FC = () => {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        {/* Home / Landing */}
        <Route index element={<HomePage />} />

        {/* Live Console (compact two-column moderation view) */}
        <Route path="console" element={<ConsolePage />} />

        {/* Live Dashboard (feature-rich charts + tabs) */}
        <Route path="dashboard" element={<DashboardPage />} />

        {/* Audio file upload */}
        <Route path="upload" element={<UploadPage />} />

        {/* Sessions */}
        <Route path="sessions" element={<SessionsPage />} />
        <Route path="sessions/:id" element={<SessionDetailPage />} />

        {/* Analytics */}
        <Route path="analytics" element={<AnalyticsPage />} />

        {/* Settings */}
        <Route path="settings" element={<SettingsPage />} />
      </Route>

      {/* 404 */}
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
};

export default AppRoutes;
