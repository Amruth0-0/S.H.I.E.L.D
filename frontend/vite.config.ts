/// <reference types="vitest" />
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// When running under `tauri dev`, TAURI_ENV_DEBUG is set by the CLI.
// clearScreen: false keeps Tauri's own terminal output visible.
// The fixed port (5173) must match tauri.conf.json -> build.devUrl.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': '/src',
    },
  },
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
  },
  envPrefix: ['VITE_', 'TAURI_ENV_'],
  test: {
    globals: true,
    environment: 'jsdom',
  },
});
