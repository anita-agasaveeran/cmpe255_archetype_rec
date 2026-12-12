import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs on :8000 and the app on :5173. Proxying /api keeps the
// browser on one origin, so the FastAPI app needs no CORS middleware locally. In
// production VITE_API_BASE points at the Lambda function URL, which sets CORS itself.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
    },
  },
});
