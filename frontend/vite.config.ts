import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In dev, the backend runs separately on :8000; proxy every API path the
// app calls so the frontend can always use relative URLs ('/tenants', ...)
// -- identical code path whether it's running under `vite dev` or served
// by FastAPI itself in production (same origin, no proxy needed there).
const BACKEND = "http://127.0.0.1:8000";
const API_PATHS = ["/health", "/tenants", "/search", "/ingest", "/events"];

export default defineConfig(({ command }) => ({
  plugins: [react(), tailwindcss()],
  // The production build is served by FastAPI under /ui/ (api/main.py
  // mounts frontend/dist there), so built asset URLs need that prefix.
  // The dev server serves from its own root (http://localhost:5173/), not
  // under /ui/, so only the build needs this -- `command` tells them apart.
  base: command === "build" ? "/ui/" : "/",
  server: {
    port: 5173,
    proxy: Object.fromEntries(API_PATHS.map((p) => [p, { target: BACKEND, changeOrigin: true }])),
  },
  build: {
    outDir: "dist",
  },
}));
