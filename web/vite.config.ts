import { readFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Vite dev middleware normally rejects dynamic JS imports under /public/ (?import)
 * with HTTP 500. Serving public/ort/* directly during dev mirrors static production
 * hosting (Vercel / GitHub Pages) while preserving ort.env.wasm.wasmPaths = "/ort/".
 */
function servePublicOrtInDev(): Plugin {
  const ortPublicDir = resolve(__dirname, "public/ort");
  return {
    name: "serve-public-ort-in-dev",
    configureServer(server) {
      server.middlewares.use("/ort", (req, res, next) => {
        const cleanPath = (req.url ?? "").split("?")[0].replace(/^\/+/, "");
        if (!cleanPath || cleanPath.includes("..")) {
          next();
          return;
        }
        const filePath = join(ortPublicDir, cleanPath);
        if (!existsSync(filePath)) {
          next();
          return;
        }
        if (cleanPath.endsWith(".mjs") || cleanPath.endsWith(".js")) {
          res.setHeader("Content-Type", "application/javascript; charset=utf-8");
        } else if (cleanPath.endsWith(".wasm")) {
          res.setHeader("Content-Type", "application/wasm");
        }
        res.statusCode = 200;
        res.end(readFileSync(filePath));
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), servePublicOrtInDev()],
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  assetsInclude: ["**/*.onnx", "**/*.wasm"],
});
