import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import AppLayout from './components/layout/AppLayout';
import HomePage from './pages/HomePage';
import ConsolePage from './pages/ConsolePage';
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

        {/* Live Console (primary moderation view) */}
        <Route path="console" element={<ConsolePage />} />

        {/* Audio file upload */}
        <Route path="upload" element={<UploadPage />} />

        {/* Sessions */}
        <Route path="sessions" element={<SessionsPage />} />
        <Route path="sessions/:id" element={<SessionDetailPage />} />

        {/* Analytics */}
        <Route path="analytics" element={<AnalyticsPage />} />

        {/* Settings */}
        <Route path="settings" element={<SettingsPage />} />

        {/* Legacy redirect: /dashboard → / */}
        <Route path="dashboard" element={<Navigate to="/" replace />} />
      </Route>

      {/* 404 */}
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
};

export default AppRoutes;
