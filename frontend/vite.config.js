import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Razvoj: `npm run dev` (http://localhost:5173), API pozivi idu na Flask (python -B api_server.py, port 5050).
// Produkcija: `npm run build` -> dist/, koji Flask posluzuje na http://127.0.0.1:5050/.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:5050" } },
  build: { outDir: "dist", emptyOutDir: true },
});
