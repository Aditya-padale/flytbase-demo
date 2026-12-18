import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://localhost:8000",
      "/scenarios": "http://localhost:8000",
      "/scenario": "http://localhost:8000",
      "/video": "http://localhost:8000",
      "/logs": "http://localhost:8000",
      "/alerts": "http://localhost:8000",
      "/tracks": "http://localhost:8000",
      "/frames": "http://localhost:8000",
      "/summary": "http://localhost:8000",
      "/ask": "http://localhost:8000",
      "/api": "http://localhost:8000",
    },
  },
});
