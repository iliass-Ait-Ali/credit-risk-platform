import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `base: "./"` + HashRouter lets FastAPI serve the built app from "/" with no
// server-side route fallback. In dev, /v1 is proxied to the API so the session
// cookie stays same-origin.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/v1": "http://127.0.0.1:8000" },
  },
  build: { outDir: "dist", sourcemap: false },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
