/**
 * Client-side Plane-Orthogonal-to-Skin (POS) remote photoplethysmography (rPPG).
 *
 * Reference: Wang et al., "Algorithmic Principles of Remote PPG", IEEE TBME 2017.
 * Extracts spatially averaged RGB pixels from a centered forehead/cheek ROI box,
 * computes POS pulse projection S = S1 + alpha * S2 over sliding ~1.6s windows,
 * causally resamples to 50 Hz, and runs causal Butterworth bandpass filters to
 * produce real-time pulse waveform, respiratory modulation, HR, HRV RMSSD, and SQI.
 */

import { createBandpassChain, evaluateWindowSqi } from "../dsp/causalFilter";
import type { RppgTelemetrySnapshot } from "../types";

const TARGET_FS_HZ = 50;
const WINDOW_SAMPLES = 1500; // 30s at 50 Hz
const RING_CAPACITY = 2000;
const POS_WINDOW_FRAMES = 45; // ~1.5s at 30fps

interface RgbFrameSample {
  tMs: number;
  r: number;
  g: number;
  b: number;
}

export class PosRppgExtractor {
  private readonly rawFrames: RgbFrameSample[] = [];
  private readonly ppgBandpass = createBandpassChain(0.65, 4.0, TARGET_FS_HZ);
  private readonly respBandpass = createBandpassChain(0.12, 0.5, TARGET_FS_HZ);

  private readonly ecgProxyRing = new Float32Array(RING_CAPACITY);
  private readonly ppgRing = new Float32Array(RING_CAPACITY);
  private readonly respRing = new Float32Array(RING_CAPACITY);

  private ringHead = 0;
  private totalSamples50Hz = 0;
  private lastSampleTimeMs: number | null = null;
  private lastPosVal = 0;
  private prevDerivative = 0;
  private lastFpsUpdateMs = 0;
  private frameCounter = 0;
  private currentFps = 0;
  private latestLuma = 0;

  reset(): void {
    this.rawFrames.length = 0;
    this.ppgBandpass.reset();
    this.respBandpass.reset();
    this.ecgProxyRing.fill(0);
    this.ppgRing.fill(0);
    this.respRing.fill(0);
    this.ringHead = 0;
    this.totalSamples50Hz = 0;
    this.lastSampleTimeMs = null;
    this.lastPosVal = 0;
    this.prevDerivative = 0;
    this.frameCounter = 0;
    this.currentFps = 0;
    this.latestLuma = 0;
  }

  /**
   * Samples the central facial ROI (forehead + upper cheeks) directly from a video
   * canvas frame on-device. Pixel buffers never leave browser memory.
   */
  ingestVideoFrame(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    timestampMs: number
  ): { roiX: number; roiY: number; roiW: number; roiH: number } {
    const roiW = Math.max(24, Math.floor(width * 0.28));
    const roiH = Math.max(24, Math.floor(height * 0.24));
    const roiX = Math.floor((width - roiW) * 0.5);
    const roiY = Math.floor(height * 0.24);

    const img = ctx.getImageData(roiX, roiY, roiW, roiH).data;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let count = 0;

    // Subsample every 2nd pixel in ROI for minimal CPU overhead at 30fps.
    for (let y = 0; y < roiH; y += 2) {
      for (let x = 0; x < roiW; x += 2) {
        const idx = (y * roiW + x) * 4;
        sumR += img[idx];
        sumG += img[idx + 1];
        sumB += img[idx + 2];
        count++;
      }
    }

    const r = count > 0 ? sumR / count : 1;
    const g = count > 0 ? sumG / count : 1;
    const b = count > 0 ? sumB / count : 1;
    this.latestLuma = 0.299 * r + 0.587 * g + 0.114 * b;

    this.frameCounter++;
    if (this.lastFpsUpdateMs === 0) {
      this.lastFpsUpdateMs = timestampMs;
    } else if (timestampMs - this.lastFpsUpdateMs >= 1000) {
      this.currentFps = Number(
        ((this.frameCounter * 1000) / (timestampMs - this.lastFpsUpdateMs)).toFixed(1)
      );
      this.frameCounter = 0;
      this.lastFpsUpdateMs = timestampMs;
    }

    this.rawFrames.push({ tMs: timestampMs, r, g, b });
    if (this.rawFrames.length > 180) {
      this.rawFrames.shift();
    }

    const posSample = this.computeLatestPosValue();
    this.pushResampled50Hz(timestampMs, posSample);

    return { roiX, roiY, roiW, roiH };
  }

  private computeLatestPosValue(): number {
    const n = Math.min(this.rawFrames.length, POS_WINDOW_FRAMES);
    if (n < 8) return 0;

    const start = this.rawFrames.length - n;
    let meanR = 0;
    let meanG = 0;
    let meanB = 0;
    for (let i = start; i < this.rawFrames.length; i++) {
      meanR += this.rawFrames[i].r;
      meanG += this.rawFrames[i].g;
      meanB += this.rawFrames[i].b;
    }
    meanR = Math.max(1e-3, meanR / n);
    meanG = Math.max(1e-3, meanG / n);
    meanB = Math.max(1e-3, meanB / n);

    const s1 = new Float64Array(n);
    const s2 = new Float64Array(n);
    let m1 = 0;
    let m2 = 0;

    for (let k = 0; k < n; k++) {
      const f = this.rawFrames[start + k];
      const rn = f.r / meanR;
      const gn = f.g / meanG;
      const bn = f.b / meanB;
      // Orthogonal skin-reflection projection planes (Wang et al. Eq. 6)
      s1[k] = gn - bn;
      s2[k] = gn + bn - 2 * rn;
      m1 += s1[k];
      m2 += s2[k];
    }
    m1 /= n;
    m2 /= n;

    let v1 = 0;
    let v2 = 0;
    for (let k = 0; k < n; k++) {
      const d1 = s1[k] - m1;
      const d2 = s2[k] - m2;
      v1 += d1 * d1;
      v2 += d2 * d2;
    }
    const std1 = Math.sqrt(v1 / n);
    const std2 = Math.sqrt(v2 / n);
    const alpha = std2 > 1e-6 ? std1 / std2 : 0;

    // Evaluate mean-centered latest POS sample so overlap preserves AC pulse energy.
    const latest = n - 1;
    const h = (s1[latest] - m1) + alpha * (s2[latest] - m2);
    return Number.isFinite(h) ? h : 0;
  }

  private pushResampled50Hz(tMs: number, posSample: number): void {
    const dtStepMs = 1000 / TARGET_FS_HZ;
    if (this.lastSampleTimeMs === null) {
      this.lastSampleTimeMs = tMs;
      this.lastPosVal = posSample;
      this.write50HzSample(posSample);
      return;
    }

    const elapsed = tMs - this.lastSampleTimeMs;
    if (elapsed < dtStepMs) {
      this.lastPosVal = posSample;
      return;
    }

    const steps = Math.min(25, Math.floor(elapsed / dtStepMs));
    for (let s = 1; s <= steps; s++) {
      const frac = s / steps;
      const interp = this.lastPosVal + frac * (posSample - this.lastPosVal);
      this.write50HzSample(interp);
    }
    this.lastSampleTimeMs += steps * dtStepMs;
    this.lastPosVal = posSample;
  }

  private write50HzSample(rawPos: number): void {
    // Causal bandpass separates cardiac pulse and respiratory baseline modulation.
    const ppgFiltered = this.ppgBandpass.step(rawPos);
    const respFiltered = this.respBandpass.step(rawPos);

    // Derive pulse-slope harmonic surrogate for the 1st model channel so TCNEdge's
    // per-channel standardized dual stem still sees sharp systolic upstroke timing
    // when hardware ECG electrodes are absent in webcam-only mode.
    const idxPrev = (this.ringHead - 1 + RING_CAPACITY) % RING_CAPACITY;
    const d1 = ppgFiltered - this.ppgRing[idxPrev];
    const ecgProxy = d1 - 0.35 * this.prevDerivative;
    this.prevDerivative = d1;

    this.ecgProxyRing[this.ringHead] = ecgProxy;
    this.ppgRing[this.ringHead] = ppgFiltered;
    this.respRing[this.ringHead] = respFiltered;

    this.ringHead = (this.ringHead + 1) % RING_CAPACITY;
    this.totalSamples50Hz++;
  }

  hasFullWindow(): boolean {
    return this.totalSamples50Hz >= WINDOW_SAMPLES;
  }

  getTotalSamples50Hz(): number {
    return this.totalSamples50Hz;
  }

  /** Returns last `count` 50 Hz samples in chronological order for live rendering. */
  getRecentWaveforms(count: number): {
    ecg: Float32Array;
    ppg: Float32Array;
    resp: Float32Array;
  } {
    const n = Math.min(count, Math.min(this.totalSamples50Hz, RING_CAPACITY));
    const ecg = new Float32Array(n);
    const ppg = new Float32Array(n);
    const resp = new Float32Array(n);

    for (let i = 0; i < n; i++) {
      const idx = (this.ringHead - n + i + RING_CAPACITY) % RING_CAPACITY;
      ecg[i] = this.ecgProxyRing[idx];
      ppg[i] = this.ppgRing[idx];
      resp[i] = this.respRing[idx];
    }
    return { ecg, ppg, resp };
  }

  /** Builds flattened Float32Array[3 * 1500] matching ONNX input contract [1, 3, 1500]. */
  getInferenceTensorData(): Float32Array | null {
    if (!this.hasFullWindow()) return null;
    const recent = this.getRecentWaveforms(WINDOW_SAMPLES);
    const out = new Float32Array(3 * WINDOW_SAMPLES);
    out.set(recent.ecg, 0);
    out.set(recent.ppg, WINDOW_SAMPLES);
    out.set(recent.resp, 2 * WINDOW_SAMPLES);
    return out;
  }

  /** Computes HR, HRV RMSSD, RR estimate, and Signal Quality Index over recent buffer. */
  computeSnapshot(): RppgTelemetrySnapshot {
    const bufferFillPct = Math.min(100, Math.round((this.totalSamples50Hz / WINDOW_SAMPLES) * 100));
    const lookSamples = Math.min(this.totalSamples50Hz, TARGET_FS_HZ * 15);
    if (lookSamples < TARGET_FS_HZ * 4) {
      return {
        hrBpm: null,
        hrvRmssdMs: null,
        rrRpm: null,
        sqi: 0,
        fps: this.currentFps,
        lumaMean: Math.round(this.latestLuma),
        bufferFillPct,
      };
    }

    const { ppg, resp } = this.getRecentWaveforms(lookSamples);
    let sqi = evaluateWindowSqi(ppg, TARGET_FS_HZ);
    // Gate extreme low-light or saturated webcam exposure cleanly.
    if (this.latestLuma < 28 || this.latestLuma > 240) {
      sqi = Math.min(sqi, 0.35);
    }

    // Peak detection with physiological refractory period (0.35s => max ~171 bpm)
    let mean = 0;
    for (let i = 0; i < ppg.length; i++) mean += ppg[i];
    mean /= ppg.length;
    let varSum = 0;
    for (let i = 0; i < ppg.length; i++) {
      const d = ppg[i] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / ppg.length);
    const threshold = mean + 0.55 * std;
    const refractorySamples = Math.floor(0.36 * TARGET_FS_HZ);

    const peakIndices: number[] = [];
    for (let i = 2; i < ppg.length - 2; i++) {
      const v = ppg[i];
      if (
        v > threshold &&
        v >= ppg[i - 1] &&
        v > ppg[i + 1] &&
        v >= ppg[i - 2] &&
        v > ppg[i + 2]
      ) {
        if (peakIndices.length === 0 || i - peakIndices[peakIndices.length - 1] >= refractorySamples) {
          peakIndices.push(i);
        } else if (v > ppg[peakIndices[peakIndices.length - 1]]) {
          peakIndices[peakIndices.length - 1] = i;
        }
      }
    }

    const ibiMs: number[] = [];
    for (let i = 1; i < peakIndices.length; i++) {
      const dtMs = ((peakIndices[i] - peakIndices[i - 1]) / TARGET_FS_HZ) * 1000;
      if (dtMs >= 330 && dtMs <= 1500) {
        ibiMs.push(dtMs);
      }
    }

    let hrBpm: number | null = null;
    let hrvRmssdMs: number | null = null;
    if (ibiMs.length >= 3) {
      const sorted = [...ibiMs].sort((a, b) => a - b);
      const medianIbi = sorted[Math.floor(sorted.length / 2)];
      hrBpm = Number((60000 / medianIbi).toFixed(1));

      let sqDiff = 0;
      let diffCount = 0;
      for (let i = 1; i < ibiMs.length; i++) {
        const d = ibiMs[i] - ibiMs[i - 1];
        if (Math.abs(d) < 250) {
          sqDiff += d * d;
          diffCount++;
        }
      }
      if (diffCount >= 2) {
        hrvRmssdMs = Number(Math.sqrt(sqDiff / diffCount).toFixed(1));
      }
    }

    // Estimate respiratory rate via zero-crossings on the slow respiratory band.
    let rrRpm: number | null = null;
    if (resp.length >= TARGET_FS_HZ * 8) {
      let crossings = 0;
      for (let i = 1; i < resp.length; i++) {
        if (resp[i - 1] <= 0 && resp[i] > 0) crossings++;
      }
      const durationMin = resp.length / TARGET_FS_HZ / 60;
      const estRr = crossings / durationMin;
      if (estRr >= 6 && estRr <= 36) {
        rrRpm = Number(estRr.toFixed(1));
      }
    }

    return {
      hrBpm,
      hrvRmssdMs,
      rrRpm,
      sqi,
      fps: this.currentFps,
      lumaMean: Math.round(this.latestLuma),
      bufferFillPct,
    };
  }
}
