import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import AppLayout from './components/layout/AppLayout';
import ProtectedRoute from './components/Auth/ProtectedRoute';
import RequiresAccount from './components/Auth/RequiresAccount';
import LoginPage from './pages/LoginPage';
import HomePage from './pages/HomePage';
import ConsolePage from './pages/ConsolePage';
import DashboardPage from './pages/DashboardPage';
import UploadPage from './pages/UploadPage';
import SessionsPage from './pages/SessionsPage';
import SessionDetailPage from './pages/SessionDetailPage';
import HistoryPage from './pages/HistoryPage';
import HistoryDetailPage from './pages/HistoryDetailPage';
import AnalyticsPage from './pages/AnalyticsPage';
import SettingsPage from './pages/SettingsPage';
import NotFoundPage from './pages/NotFoundPage';

const AppRoutes: React.FC = () => {
  return (
    <Routes>
      {/* ── Public routes ─────────────────────────────────────────────── */}
      <Route path="/login" element={<LoginPage />} />

      {/* ── Protected routes (require authentication) ─────────────────── */}
      <Route element={<ProtectedRoute />}>
        <Route element={<AppLayout />}>
          {/* Home / Landing */}
          <Route index element={<HomePage />} />

          {/* Live Console (compact two-column moderation view) */}
          <Route path="console" element={<ConsolePage />} />

          {/* Live Dashboard (feature-rich charts + tabs) */}
          <Route path="dashboard" element={<DashboardPage />} />

          {/* Audio file upload */}
          <Route path="upload" element={<UploadPage />} />

          {/* Saved data: a guest demo gets a "sign in" page instead */}
          <Route element={<RequiresAccount />}>
            {/* Legacy sessions routes (kept for backward compat) */}
            <Route path="sessions" element={<SessionsPage />} />
            <Route path="sessions/:id" element={<SessionDetailPage />} />

            {/* History browser (backed by /history API with auth) */}
            <Route path="history" element={<HistoryPage />} />
            <Route path="history/:id" element={<HistoryDetailPage />} />

            {/* Analytics */}
            <Route path="analytics" element={<AnalyticsPage />} />
          </Route>

          {/* Settings */}
          <Route path="settings" element={<SettingsPage />} />
        </Route>
      </Route>

      {/* Redirect /register → /login (combined page handles both modes) */}
      <Route path="/register" element={<Navigate to="/login" replace />} />

      {/* 404 */}
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
};

export default AppRoutes;

