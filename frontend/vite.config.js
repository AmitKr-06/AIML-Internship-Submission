import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "/ui/", // FastAPI serves the build at /ui
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://localhost:8000" }, // dev: open http://localhost:5173/ui/
  },
  build: { outDir: "dist" },
  test: { environment: "jsdom", globals: true, setupFiles: "./src/setupTests.js" },
});