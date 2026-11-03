import React, { lazy } from 'react';
import { Routes, Route, Navigate, useParams } from 'react-router-dom';
import AppLayout from './components/layout/AppLayout';
import ProtectedRoute from './components/Auth/ProtectedRoute';
import RequiresAccount from './components/Auth/RequiresAccount';
import LoginPage from './pages/LoginPage';
import HomePage from './pages/HomePage';
import ConsolePage from './pages/ConsolePage';

// Chart-heavy and secondary pages load on first visit (recharts is most of the
// bundle); Login, Home and the Live Console stay in the main chunk.
// AppLayout wraps the page in <Suspense>, so the navbar stays up while loading.
const DashboardPage = lazy(() => import('./pages/DashboardPage'));
const UploadPage = lazy(() => import('./pages/UploadPage'));
const HistoryPage = lazy(() => import('./pages/HistoryPage'));
const HistoryDetailPage = lazy(() => import('./pages/HistoryDetailPage'));
const AnalyticsPage = lazy(() => import('./pages/AnalyticsPage'));
const ReviewPage = lazy(() => import('./pages/ReviewPage'));
const SettingsPage = lazy(() => import('./pages/SettingsPage'));
import NotFoundPage from './pages/NotFoundPage';

/** `/sessions/:id` → `/history/:id`. */
function SessionRedirect() {
  const { id } = useParams();
  return <Navigate to={`/history/${id ?? ''}`} replace />;
}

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
            {/* History browser (backed by /history API with auth) */}
            <Route path="history" element={<HistoryPage />} />
            <Route path="history/:id" element={<HistoryDetailPage />} />

            {/* Analytics */}
            <Route path="analytics" element={<AnalyticsPage />} />

            {/* Human review of saved decisions (every role reviews its own sessions) */}
            <Route path="review" element={<ReviewPage />} />
          </Route>

          {/* Settings */}
          <Route path="settings" element={<SettingsPage />} />
        </Route>
      </Route>

      {/* Old Sessions pages: History shows the same sessions, saved */}
      <Route path="/sessions" element={<Navigate to="/history" replace />} />
      <Route path="/sessions/:id" element={<SessionRedirect />} />

      {/* Redirect /register → /login (combined page handles both modes) */}
      <Route path="/register" element={<Navigate to="/login" replace />} />

      {/* 404 */}
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
};

export default AppRoutes;

