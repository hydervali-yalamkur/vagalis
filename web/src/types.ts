export type DataMode = "replay" | "webcam";

export type DriftState = "NORMAL" | "WATCH" | "ESCALATE" | "DEGRADED_SQI";

export type ChannelKey = "ecg" | "ppg" | "resp";

export type ExecutionBackend = "WebGPU" | "WASM SIMD" | "Initializing" | "Error";

export interface ReplayManifestEntry {
  patient_id: string;
  slug: string;
  file: string;
  profile: "stable" | "transitioning" | "high_risk";
  title: string;
  subtitle: string;
  window_count: number;
  duration_sec: number;
  positive_windows: number;
  payload_kb: number;
}

export interface ReplayManifest {
  cohort_split: string;
  model: {
    file: string;
    precision: string;
    size_kb: number;
  };
  replays: ReplayManifestEntry[];
}

export interface ReplayVitals {
  hr_bpm: number | null;
  rr_rpm: number | null;
  spo2_pct: number | null;
}

export interface ReplayDeltas {
  d_hr: number | null;
  d_rr: number | null;
  d_spo2: number | null;
}

export interface ReplayWindowMeta {
  window_id: string;
  timestamp_sec: number;
  sqi: number;
  reference_label: number;
  reference_stress_index: number;
  vitals: ReplayVitals;
  deltas: ReplayDeltas;
}

export interface ReplayRecording {
  patient_id: string;
  profile: "stable" | "transitioning" | "high_risk";
  title: string;
  subtitle: string;
  split: string;
  fs_hz: number;
  window_sec: number;
  stride_sec: number;
  duration_sec: number;
  channels: {
    ecg: number[];
    ppg: number[];
    resp: number[];
  };
  windows: ReplayWindowMeta[];
}

export interface ChannelAttribution {
  ecg: number;
  ppg: number;
  resp: number;
}

export interface EdgeInferenceResult {
  windowId: string;
  timestampSec: number;
  sqi: number;
  instabilityProb: number;
  autonomicStressIndex: number;
  attribution: ChannelAttribution;
  latencyMs: number;
  backend: ExecutionBackend;
  suppressedBySqi: boolean;
  vitals: ReplayVitals;
  deltas: ReplayDeltas;
  referenceLabel?: number;
}

export interface StateTransitionEvent {
  windowId: string;
  timestampSec: number;
  from: DriftState;
  to: DriftState;
  probability: number;
  sqi: number;
  reason: string;
}

export interface HysteresisSnapshot {
  state: DriftState;
  activeRiskState: Exclude<DriftState, "DEGRADED_SQI">;
  watchStreak: number;
  escalateStreak: number;
  recoveryStreak: number;
  transitionLog: StateTransitionEvent[];
}

export interface SbarCitation {
  windowId: string;
  timestampSec: number;
  probability: number;
  state: DriftState;
  summary: string;
}

export interface SbarBrief {
  anchorWindowId: string;
  anchorTimestampSec: number;
  severity: DriftState;
  headline: string;
  situation: string;
  background: string;
  assessment: string;
  recommendation: string;
  dominantChannel: ChannelKey;
  citations: SbarCitation[];
  deidentifiedContextBytes: number;
}

export interface RppgTelemetrySnapshot {
  hrBpm: number | null;
  hrvRmssdMs: number | null;
  rrRpm: number | null;
  sqi: number;
  fps: number;
  lumaMean: number;
  bufferFillPct: number;
}
