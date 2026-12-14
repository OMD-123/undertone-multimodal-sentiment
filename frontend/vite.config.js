import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Production build goes to ../web/dist and is served by Flask (python app.py) at /.
// During development, `npm run dev` serves the page on :5173 and forwards API calls to Flask on :5000.
const FLASK = "http://127.0.0.1:5000";

export default defineConfig(({ command }) => ({
  plugins: [react()],
  base: command === "build" ? "/static/dist/" : "/",
  build: { outDir: "../web/dist", emptyOutDir: true },
  server: {
    port: 5173,
    proxy: { "/api": FLASK, "/samples": FLASK, "/static/media": FLASK },
  },
}));
