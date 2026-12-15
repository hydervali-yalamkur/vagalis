/**
 * Client-side ONNX Runtime Web inference engine for quantized TCNEdge INT8.
 *
 * Uses a module-level singleton Promise around wasm configuration and
 * InferenceSession.create so React StrictMode's double-mount never triggers
 * concurrent initWasm() calls. Forces numThreads = 1 and wasmPaths = "/ort/"
 * so execution works reliably without Cross-Origin Isolation headers.
 */

import * as ort from "onnxruntime-web";
import type { ChannelAttribution, ExecutionBackend } from "../types";

export interface RawOnnxPrediction {
  instabilityProb: number;
  autonomicStressIndex: number;
  attribution: ChannelAttribution;
  latencyMs: number;
  backend: ExecutionBackend;
}

interface SingletonSessionState {
  session: ort.InferenceSession;
  backend: ExecutionBackend;
  modelBytes: number;
}

// Module-level singleton guarantees one initWasm() + InferenceSession lifecycle
// across StrictMode remounts and component re-renders.
let singletonSessionPromise: Promise<SingletonSessionState> | null = null;
let singletonState: SingletonSessionState | null = null;

function resolveAssetUrl(path: string): string {
  const base = import.meta.env.BASE_URL ?? "/";
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}${path.replace(/^\//, "")}`;
}

async function createSingletonSession(modelUrl: string): Promise<SingletonSessionState> {
  ort.env.wasm.wasmPaths = resolveAssetUrl("/ort/");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;

  const resp = await fetch(resolveAssetUrl(modelUrl));
  if (!resp.ok) {
    throw new Error(`Failed to fetch ONNX model (${resp.status})`);
  }
  const buf = await resp.arrayBuffer();

  // Default cleanly to WASM SIMD with single-thread execution for universal
  // compatibility across localhost and static deployments without COOP/COEP headers.
  const session = await ort.InferenceSession.create(buf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });

  // Smoke-test zero-tensor inference inside the singleton setup.
  const zeros = new Float32Array(3 * 1500);
  const warmupTensor = new ort.Tensor("float32", zeros, [1, 3, 1500]);
  const outputs = await session.run({ waveforms: warmupTensor });
  warmupTensor.dispose?.();
  for (const key of Object.keys(outputs)) {
    outputs[key]?.dispose?.();
  }

  const state: SingletonSessionState = {
    session,
    backend: "WASM SIMD",
    modelBytes: buf.byteLength,
  };
  singletonState = state;
  return state;
}

export class EdgeOnnxEngine {
  private isRunning = false;

  get backend(): ExecutionBackend {
    return singletonState ? singletonState.backend : "Initializing";
  }

  get modelSizeKb(): number {
    return singletonState ? Number((singletonState.modelBytes / 1024).toFixed(2)) : 0;
  }

  get ready(): boolean {
    return singletonState !== null;
  }

  async initialize(modelUrl = "/models/tcn_edge_int8.onnx"): Promise<void> {
    if (singletonState) return;
    if (!singletonSessionPromise) {
      singletonSessionPromise = createSingletonSession(modelUrl).catch((err) => {
        singletonSessionPromise = null;
        throw err;
      });
    }
    await singletonSessionPromise;
  }

  async predict(waveformData: Float32Array): Promise<RawOnnxPrediction> {
    if (!singletonState) {
      throw new Error("ONNX session has not finished initializing.");
    }
    if (waveformData.length !== 3 * 1500) {
      throw new Error(`Expected 4,500 floats ([1, 3, 1500]), got ${waveformData.length}`);
    }
    if (this.isRunning) {
      await new Promise((r) => setTimeout(r, 8));
    }

    this.isRunning = true;
    try {
      const inputTensor = new ort.Tensor("float32", waveformData, [1, 3, 1500]);
      const t0 = performance.now();
      const outputs = await singletonState.session.run({ waveforms: inputTensor });
      const latencyMs = Number((performance.now() - t0).toFixed(2));

      const probArr = outputs.instability_prob.data as Float32Array;
      const stressArr = outputs.autonomic_stress_index.data as Float32Array;
      const attrArr = outputs.channel_attribution.data as Float32Array;

      const ecg = Math.max(0, Number(attrArr[0] ?? 0));
      const ppg = Math.max(0, Number(attrArr[1] ?? 0));
      const resp = Math.max(0, Number(attrArr[2] ?? 0));
      const sum = ecg + ppg + resp || 1;

      const result: RawOnnxPrediction = {
        instabilityProb: Math.max(0, Math.min(1, Number(probArr[0] ?? 0))),
        autonomicStressIndex: Math.max(0, Math.min(100, Number(stressArr[0] ?? 0))),
        attribution: {
          ecg: Number((ecg / sum).toFixed(4)),
          ppg: Number((ppg / sum).toFixed(4)),
          resp: Number((resp / sum).toFixed(4)),
        },
        latencyMs,
        backend: singletonState.backend,
      };

      inputTensor.dispose?.();
      for (const key of Object.keys(outputs)) {
        outputs[key]?.dispose?.();
      }
      return result;
    } finally {
      this.isRunning = false;
    }
  }
}
