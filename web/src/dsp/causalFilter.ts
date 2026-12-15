/**
 * Causal IIR digital signal processing in TypeScript.
 *
 * Uses Direct Form II Transposed second-order sections (biquad cascade) so
 * browser filtering behaves identically to real-time wearable firmware and our
 * Python scipy.signal.sosfilt pipeline without lookahead phase distortion.
 */

export interface BiquadCoefficients {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

export class CausalBiquad {
  private readonly c: BiquadCoefficients;
  private z1 = 0;
  private z2 = 0;

  constructor(coeffs: BiquadCoefficients) {
    this.c = coeffs;
  }

  reset(initialSample = 0): void {
    // Steady-state initialization matching sosfilt_zi scaling at sample 0.
    const gain =
      (this.c.b0 + this.c.b1 + this.c.b2) / (1 + this.c.a1 + this.c.a2 || 1);
    this.z1 = initialSample * (this.c.b1 - this.c.a1 * gain) + initialSample * (this.c.b2 - this.c.a2 * gain);
    this.z2 = initialSample * (this.c.b2 - this.c.a2 * gain);
  }

  step(x: number): number {
    const { b0, b1, b2, a1, a2 } = this.c;
    const y = b0 * x + this.z1;
    this.z1 = b1 * x - a1 * y + this.z2;
    this.z2 = b2 * x - a2 * y;
    return y;
  }
}

export class CausalFilterChain {
  private readonly sections: CausalBiquad[];
  private initialized = false;

  constructor(sections: BiquadCoefficients[]) {
    this.sections = sections.map((c) => new CausalBiquad(c));
  }

  reset(): void {
    this.initialized = false;
    for (const sec of this.sections) {
      sec.reset(0);
    }
  }

  step(sample: number): number {
    let val = sample;
    if (!this.initialized) {
      this.initialized = true;
      for (const sec of this.sections) {
        sec.reset(val);
      }
    }
    for (const sec of this.sections) {
      val = sec.step(val);
    }
    return val;
  }
}

/**
 * Audio EQ Cookbook bilinear-transform RBJ biquad highpass/lowpass stages.
 * Cascading a 2nd-order HPF + 2nd-order LPF produces a 4th-order causal
 * bandpass suitable for real-time 50 Hz rPPG pulse & respiration extraction.
 */
export function designLowpassBiquad(cutoffHz: number, fsHz: number, q = Math.SQRT1_2): BiquadCoefficients {
  const omega = (2 * Math.PI * Math.min(cutoffHz, fsHz * 0.45)) / fsHz;
  const sinW = Math.sin(omega);
  const cosW = Math.cos(omega);
  const alpha = sinW / (2 * q);
  const a0 = 1 + alpha;

  return {
    b0: ((1 - cosW) / 2) / a0,
    b1: (1 - cosW) / a0,
    b2: ((1 - cosW) / 2) / a0,
    a1: (-2 * cosW) / a0,
    a2: (1 - alpha) / a0,
  };
}

export function designHighpassBiquad(cutoffHz: number, fsHz: number, q = Math.SQRT1_2): BiquadCoefficients {
  const omega = (2 * Math.PI * Math.max(cutoffHz, 0.02)) / fsHz;
  const sinW = Math.sin(omega);
  const cosW = Math.cos(omega);
  const alpha = sinW / (2 * q);
  const a0 = 1 + alpha;

  return {
    b0: ((1 + cosW) / 2) / a0,
    b1: -(1 + cosW) / a0,
    b2: ((1 + cosW) / 2) / a0,
    a1: (-2 * cosW) / a0,
    a2: (1 - alpha) / a0,
  };
}

export function createBandpassChain(lowHz: number, highHz: number, fsHz: number): CausalFilterChain {
  // Two cascaded HPF + LPF pairs give steep out-of-band rejection with flat passband.
  return new CausalFilterChain([
    designHighpassBiquad(lowHz, fsHz, 0.5411961),
    designHighpassBiquad(lowHz, fsHz, 1.306563),
    designLowpassBiquad(highHz, fsHz, 0.5411961),
    designLowpassBiquad(highHz, fsHz, 1.306563),
  ]);
}

/**
 * Evaluates a causal Signal Quality Index in [0, 1] from waveform energy,
 * flatline ratio, clipping spikes, and physiological autocorrelation.
 */
export function evaluateWindowSqi(signal: Float32Array, fsHz: number): number {
  const n = signal.length;
  if (n < fsHz * 4) return 0;

  let mean = 0;
  let validCount = 0;
  for (let i = 0; i < n; i++) {
    const v = signal[i];
    if (Number.isFinite(v)) {
      mean += v;
      validCount++;
    }
  }
  if (validCount < n * 0.95) return 0.1;
  mean /= validCount;

  let varSum = 0;
  let flatSamples = 0;
  let spikeCount = 0;
  for (let i = 0; i < n; i++) {
    const diff = signal[i] - mean;
    varSum += diff * diff;
    if (i > 0 && Math.abs(signal[i] - signal[i - 1]) < 1e-6) {
      flatSamples++;
    }
  }
  const std = Math.sqrt(varSum / n);
  if (std < 1e-4) return 0.05;

  for (let i = 0; i < n; i++) {
    if (Math.abs(signal[i] - mean) > 6.5 * std) {
      spikeCount++;
    }
  }

  const flatPenalty = Math.max(0, Math.min(1, 1 - flatSamples / (n * 0.25)));
  const spikePenalty = Math.max(0, Math.min(1, 1 - spikeCount / (n * 0.05)));

  // Search physiological cardiac lag [40..180 bpm] autocorrelation peak.
  const minLag = Math.max(2, Math.floor((fsHz * 60) / 180));
  const maxLag = Math.min(Math.floor(n / 3), Math.ceil((fsHz * 60) / 40));
  const lookLen = Math.min(n - maxLag, fsHz * 10);
  let bestCorr = 0;

  if (lookLen > fsHz * 2) {
    for (let lag = minLag; lag <= maxLag; lag++) {
      let num = 0;
      let denA = 0;
      let denB = 0;
      for (let i = 0; i < lookLen; i++) {
        const a = signal[i] - mean;
        const b = signal[i + lag] - mean;
        num += a * b;
        denA += a * a;
        denB += b * b;
      }
      const denom = Math.sqrt(denA * denB);
      if (denom > 1e-8) {
        const corr = num / denom;
        if (corr > bestCorr) bestCorr = corr;
      }
    }
  }

  const periodicityScore = Math.max(0, Math.min(1, (bestCorr - 0.12) / 0.55));
  const rawSqi = 0.25 * flatPenalty + 0.25 * spikePenalty + 0.5 * periodicityScore;
  return Math.max(0, Math.min(1, Number(rawSqi.toFixed(3))));
}
