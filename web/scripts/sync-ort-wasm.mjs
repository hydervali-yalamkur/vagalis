import { copyFileSync, existsSync, mkdirSync, rmSync } from "node:fs";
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

const REQUIRED_FILES = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.jsep.mjs",
];

let copied = 0;
for (const filename of REQUIRED_FILES) {
  const src = join(distDir, filename);
  if (existsSync(src)) {
    copyFileSync(src, join(outDir, filename));
    copied += 1;
  }
}

console.log(`Synced ${copied} ONNX Runtime Web WASM/MJS asset(s) to public/ort/.`);
