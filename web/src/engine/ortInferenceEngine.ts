/**
 * Client-side ONNX Runtime Web inference engine for quantized TCNEdge INT8.
 *
 * Attempts WebGPU acceleration when navigator.gpu is present and cleanly falls
 * back to multi/single-thread WASM SIMD using locally bundled runtime assets.
 */

import * as ort from "onnxruntime-web/webgpu";
import type { ChannelAttribution, ExecutionBackend } from "../types";

export interface RawOnnxPrediction {
  instabilityProb: number;
  autonomicStressIndex: number;
  attribution: ChannelAttribution;
  latencyMs: number;
  backend: ExecutionBackend;
}

export class EdgeOnnxEngine {
  private session: ort.InferenceSession | null = null;
  private activeBackend: ExecutionBackend = "Initializing";
  private modelBytes = 0;
  private initPromise: Promise<void> | null = null;
  private isRunning = false;

  get backend(): ExecutionBackend {
    return this.activeBackend;
  }

  get modelSizeKb(): number {
    return Number((this.modelBytes / 1024).toFixed(2));
  }

  get ready(): boolean {
    return this.session !== null;
  }

  async initialize(modelUrl = "/models/tcn_edge_int8.onnx"): Promise<void> {
    if (this.session) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const base = import.meta.env.BASE_URL ?? "/";
        const normalizedBase = base.endsWith("/") ? base : `${base}/`;
        ort.env.wasm.wasmPaths = `${normalizedBase}ort/`;
        // Avoid SharedArrayBuffer errors when COOP/COEP headers are absent on static hosts.
        ort.env.wasm.numThreads =
          typeof globalThis.crossOriginIsolated === "boolean" && globalThis.crossOriginIsolated
            ? Math.min(4, navigator.hardwareConcurrency || 2)
            : 1;

        const resp = await fetch(`${normalizedBase}${modelUrl.replace(/^\//, "")}`);
        if (!resp.ok) {
          throw new Error(`Failed to fetch ONNX model (${resp.status})`);
        }
        const buf = await resp.arrayBuffer();
        this.modelBytes = buf.byteLength;

        const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
        if (hasWebGpu) {
          try {
            const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown | null> } }).gpu;
            const adapter = gpu ? await gpu.requestAdapter() : null;
            if (adapter) {
              this.session = await ort.InferenceSession.create(buf, {
                executionProviders: ["webgpu"],
                graphOptimizationLevel: "all",
              });
              // Smoke-test zero-tensor run so QDQ INT8 operator support on WebGPU
              // is verified before reporting WebGPU active.
              await this.smokeTestSession(this.session);
              this.activeBackend = "WebGPU";
              return;
            }
          } catch {
            this.session = null;
          }
        }

        this.session = await ort.InferenceSession.create(buf, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        await this.smokeTestSession(this.session);
        this.activeBackend = "WASM SIMD";
      } catch (err) {
        this.activeBackend = "Error";
        throw err;
      }
    })();

    return this.initPromise;
  }

  private async smokeTestSession(sess: ort.InferenceSession): Promise<void> {
    const zeros = new Float32Array(3 * 1500);
    const tensor = new ort.Tensor("float32", zeros, [1, 3, 1500]);
    const outputs = await sess.run({ waveforms: tensor });
    tensor.dispose?.();
    for (const key of Object.keys(outputs)) {
      outputs[key]?.dispose?.();
    }
  }

  async predict(waveformData: Float32Array): Promise<RawOnnxPrediction> {
    if (!this.session) {
      throw new Error("ONNX session has not finished initializing.");
    }
    if (waveformData.length !== 3 * 1500) {
      throw new Error(`Expected 4,500 floats ([1, 3, 1500]), got ${waveformData.length}`);
    }
    if (this.isRunning) {
      // Wait briefly if rapid scrub triggers overlapping predictions on a single session.
      await new Promise((r) => setTimeout(r, 8));
    }

    this.isRunning = true;
    try {
      const inputTensor = new ort.Tensor("float32", waveformData, [1, 3, 1500]);
      const t0 = performance.now();
      const outputs = await this.session.run({ waveforms: inputTensor });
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
        backend: this.activeBackend,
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
