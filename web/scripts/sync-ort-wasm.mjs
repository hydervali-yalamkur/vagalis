import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const distDir = resolve(__dirname, "../node_modules/onnxruntime-web/dist");
const outDir = resolve(__dirname, "../public/ort");

if (!existsSync(distDir)) {
  console.error("onnxruntime-web dist directory not found; run npm install first.");
  process.exit(1);
}

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

let copied = 0;
for (const entry of readdirSync(distDir)) {
  if (entry.startsWith("ort-wasm") && (entry.endsWith(".wasm") || entry.endsWith(".mjs"))) {
    copyFileSync(join(distDir, entry), join(outDir, entry));
    copied += 1;
  }
}

console.log(`Synced ${copied} ONNX Runtime Web WASM/MJS asset(s) to public/ort/.`);
