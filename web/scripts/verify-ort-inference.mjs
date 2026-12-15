/**
 * Verifies client-side ONNX Runtime Web inference against the bundled
 * quantized tcn_edge_int8.onnx model and unseen test-split replay JSONs.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";

const __dirname = dirname(fileURLToPath(import.meta.url));
const publicDir = resolve(__dirname, "../public");

const modelPath = resolve(publicDir, "models/tcn_edge_int8.onnx");
const modelBuf = readFileSync(modelPath);
const modelKb = Number((modelBuf.byteLength / 1024).toFixed(2));
assert.ok(modelKb < 500, `Expected INT8 model < 500 KB, got ${modelKb} KB`);

const session = await ort.InferenceSession.create(modelBuf, {
  graphOptimizationLevel: "all",
});

function sliceWindow(rec, winIdx) {
  const win = rec.windows[winIdx];
  const len = rec.window_sec * rec.fs_hz;
  const start = win.timestamp_sec * rec.fs_hz;
  const arr = new Float32Array(3 * len);
  for (let i = 0; i < len; i++) {
    arr[i] = rec.channels.ecg[start + i];
    arr[len + i] = rec.channels.ppg[start + i];
    arr[2 * len + i] = rec.channels.resp[start + i];
  }
  return arr;
}

const files = [
  "replays/bidmc51_stable.json",
  "replays/bidmc24_transition.json",
  "replays/bidmc40_high_risk.json",
];

const latencies = [];

for (const rel of files) {
  const rec = JSON.parse(readFileSync(resolve(publicDir, rel), "utf-8"));
  let maxProb = 0;
  let minProb = 1;
  let watchStreak = 0;
  let escalateStreak = 0;
  let reachedWatch = false;
  let reachedEscalate = false;

  for (let idx = 0; idx < rec.windows.length; idx++) {
    const tensorData = sliceWindow(rec, idx);
    const tensor = new ort.Tensor("float32", tensorData, [1, 3, 1500]);
    const t0 = performance.now();
    const out = await session.run({ waveforms: tensor });
    latencies.push(performance.now() - t0);

    const p = Number(out.instability_prob.data[0]);
    const stress = Number(out.autonomic_stress_index.data[0]);
    const attr = Array.from(out.channel_attribution.data);
    const attrSum = attr.reduce((a, b) => a + b, 0);

    assert.ok(p >= 0 && p <= 1, `Invalid prob ${p}`);
    assert.ok(stress >= 0 && stress <= 100, `Invalid stress ${stress}`);
    assert.ok(Math.abs(attrSum - 1) < 0.05, `Attribution sum ${attrSum} != 1`);

    if (p > maxProb) maxProb = p;
    if (p < minProb) minProb = p;

    watchStreak = p >= 0.55 ? watchStreak + 1 : 0;
    escalateStreak = p >= 0.7 ? escalateStreak + 1 : 0;
    if (watchStreak >= 2) reachedWatch = true;
    if (escalateStreak >= 3) reachedEscalate = true;
  }

  console.log(
    `${rec.patient_id} (${rec.profile}): windows=${rec.windows.length}, p=[${minProb.toFixed(3)}..${maxProb.toFixed(3)}], WATCH=${reachedWatch}, ESCALATE=${reachedEscalate}`
  );

  if (rec.profile === "stable") {
    assert.equal(reachedEscalate, false, "Stable patient must not reach ESCALATE");
  } else if (rec.profile === "transitioning") {
    assert.equal(reachedWatch, true, "Transitioning patient should reach WATCH");
    assert.equal(reachedEscalate, true, "Transitioning patient should reach ESCALATE");
  } else if (rec.profile === "high_risk") {
    assert.equal(reachedEscalate, true, "High-risk patient must reach ESCALATE");
  }
}

latencies.sort((a, b) => a - b);
const p50 = latencies[Math.floor(latencies.length * 0.5)];
const p95 = latencies[Math.floor(latencies.length * 0.95)];
console.log(
  `Verified ${latencies.length} ONNX Runtime Web windows (model ${modelKb} KB): p50=${p50.toFixed(2)} ms, p95=${p95.toFixed(2)} ms`
);
