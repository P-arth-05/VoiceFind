import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const API = "http://127.0.0.1:8000";

export default defineConfig({
  // Served by FastAPI at /app in production, so asset URLs must carry that prefix.
  base: "/app/",
  plugins: [react()],
  server: {
    port: 5173,
    // In development the API runs separately; forward its routes so the app can use
    // same-origin paths in both dev and production.
    proxy: {
      "/status": API,
      "/search": API,
      "/answer": API,
      "/speak": API,
      "/index": API,
      "/health": API,
      "/ws": { target: API, ws: true },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
  },
});
