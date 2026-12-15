# Vagalis — Staff-Level System Design Document

**Executive Summary:** Vagalis is an edge-first human physiological digital twin built on a **zero-server-inference architecture**. Continuous signal conditioning, signal-quality gating, and quantized temporal deep learning (`INT8` ONNX via WebGPU / WASM) execute strictly client-side in the browser. Only compact, de-identified physiological trend summaries and `window_id` evidence pointers leave the device when a hysteresis state machine confirms sustained cardiopulmonary or autonomic drift, generating a verifiable 15-second SBAR clinical brief.

> **Research & Regulatory Boundary:** Vagalis is a research and engineering prototype built on open-source clinical datasets. It is not an FDA-cleared medical device and must not be used for clinical diagnosis or treatment decisions.

---

## 1. Functional & Non-Functional SLOs

### 1.1 Functional Requirements
- **Dual Acquisition Modes:** Support deterministic replay of multi-lead ICU physiology (`ECG`, `PPG/PLETH`, `RESP` @ `125 Hz` from PhysioNet BIDMC) and live webcam remote photoplethysmography (`rPPG` via MediaPipe Face Mesh + Plane-Orthogonal-to-Skin `POS` algorithm @ `30 fps`).
- **Causal On-Device DSP & SQI Gate:** Apply causal IIR bandpass filtering, causal `125 Hz -> 50 Hz` downsampling, and per-window Signal Quality Index (`SQI`) gating prior to model inference.
- **Calibrated Drift Scoring & Attribution:** Output calibrated `instability_prob` in `[0, 1]`, continuous `autonomic_stress_index` in `[0, 100]`, and per-modality `channel_attribution` (`ECG`, `PPG`, `RESP`).
- **Verifiable Clinical Escalation:** Trigger a structured 15-second SBAR brief (`Situation`, `Background`, `Assessment`, `Recommendation`) only on sustained state transitions (`ESCALATE`), linking every claim to clickable `window_id` timestamps.

### 1.2 Non-Functional Service Level Objectives (SLOs)

| Dimension | Target SLO | Measurement & Enforcement |
| :--- | :--- | :--- |
| **Edge Inference Latency (p95)** | **`< 10 ms`** per `[1, 3, 1500]` window | Measured in-browser via `performance.now()` across WebGPU and WASM SIMD backends (`EdgeTelemetryProfiler`). |
| **Quantized Model Footprint** | **`< 500 KB`** (target `< 400 KB`) | `INT8` quantized ONNX graph (`TCNEdge`), sized to fit inside edge L2/L3 cache or wearable MCU/NPU SRAM. |
| **UI Render Frame Budget** | **`60 fps`** (`< 16.6 ms` frame time) | Multi-lead waveform canvas decoupled from ONNX inference worker via ring buffers. |
| **Raw Waveform Egress** | **`0 bytes`** transmitted off-device | Enforced by architecture: raw `ECG`/`PPG`/`RESP` arrays and webcam frames never cross the browser network boundary. |
| **Calibration & Generalization** | **Zero subject leakage;** tracked Brier score | Strict patient-level `70/15/15` splits (`bidmc01`–`bidmc53`); post-hoc temperature scaling logged to `benchmarks/results.json`. |
| **False-Alarm Suppression** | **Zero inference on `SQI < 0.70`** | Hard SQI gate + 3-window hysteresis state machine prevents single-spike or loose-sensor false escalations. |

---

## 2. End-to-End Architecture & Sequence Flow

### 2.1 Component Topology

```mermaid
flowchart LR
    subgraph ACQ["1. Signal Acquisition (Client-Side)"]
        A1["PhysioNet Replay Engine (ECG + PPG + Resp @ 125 Hz)"]
        A2["Live Webcam rPPG (Browser Camera -> POS Algorithm)"]
    end

    subgraph DSP["2. Causal On-Device DSP & Quality Gate"]
        B1["Causal Butterworth Bandpass (sosfilt + sosfilt_zi)"]
        B2["Causal Anti-Aliased Resampler (125 Hz -> 50 Hz)"]
        B3["Signal Quality Index (SQI >= 0.70) Gate"]
        B4["Sliding Window Ring Buffer (30s window, 5s stride)"]
    end

    subgraph EDGE["3. Client-Side Edge Inference (ONNX Runtime Web)"]
        C1["WebGPU / WASM Execution Provider"]
        C2["INT8 Multi-Scale 1D-TCN (< 500 KB)"]
        C3["Edge Telemetry Profiler (p95 ms, RAM, FPS)"]
    end

    subgraph CLIN["4. Drift Triage & Verifiable SBAR Layer"]
        D1["Hysteresis Drift State Machine (NORMAL / WATCH / ESCALATE)"]
        D2["SBAR Brief Generator (De-identified Metrics Only)"]
        D3["Clinician UI (15s SBAR + Clickable Window Evidence)"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2 --> B3 --> B4 --> C1 --> C2 --> D1
    C1 --> C3 --> D3
    D1 -->|"Trigger only on ESCALATE"| D2 --> D3
    D1 --> D3
```

### 2.2 End-to-End Runtime Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as Clinician / Operator
    participant Acq as Signal Acquisition (Replay / Webcam)
    participant DSP as Causal DSP & SQI Worker
    participant ORT as ONNX Runtime Web (INT8 TCNEdge)
    participant SM as Hysteresis State Machine
    participant UI as Clinician Dashboard
    participant Brief as SBAR Brief Endpoint (External Boundary)

    Acq->>DSP: Stream raw samples (125 Hz multi-lead or 30 fps RGB)
    DSP->>DSP: Apply causal sosfilt bandpass + causal 50 Hz downsampling
    DSP->>DSP: Slice 30s window (5s stride) & compute SQI
    alt SQI < 0.70 (Motion artifact or sensor detach)
        DSP-->>UI: Emit DEGRADED_SQI badge (suppress ML inference)
    else SQI >= 0.70
        DSP->>ORT: Tensor [1, 3, 1500] float32 (stays in browser RAM)
        ORT-->>SM: instability_prob, stress_index, channel_attribution, inference_ms
        ORT-->>UI: Update Edge Chip Telemetry (p95 ms, backend, model KB)
        SM->>SM: Evaluate hysteresis counters (NORMAL -> WATCH -> ESCALATE)
        alt State == ESCALATE (sustained drift confirmed)
            SM->>Brief: Send ONLY de-identified TelemetryWindow + deltas + window_id[]
            Brief-->>UI: Return structured SBAR JSON anchored to window_id[]
        else State == NORMAL or WATCH
            SM-->>UI: Update live risk gauge & attribution bars (no external call)
        end
    end
    User->>UI: Click SBAR evidence timestamp (e.g., w_0042)
    UI->>UI: Jump waveform canvas directly to local window w_0042
```

---

## 3. Low-Level Design (LLD) & Data Contracts

### 3.1 Signal Processing Pipeline (`ml/data/`)
- **Open-Source Clinical Dataset:** PhysioNet **BIDMC PPG and Respiration Dataset (v1.0.0)** — `53` ICU patient recordings (`8 min` each, `125 Hz` synchronized `ECG`, `PPG/PLETH`, and impedance `RESP`, plus `1 Hz` reference `HR`, `PULSE`, `RESP`, and `SpO2`).
- **Causal Bandpass Filters (`sosfilt` + `sosfilt_zi`):**
  - **ECG:** 4th-order Butterworth `0.5 – 20.0 Hz` (strips baseline wander and anti-aliases below the `25 Hz` Nyquist of `50 Hz`).
  - **PPG:** 4th-order Butterworth `0.5 – 8.0 Hz` (isolates cardiac pulse morphology and removes DC drift).
  - **Respiration:** 4th-order Butterworth `0.1 – 0.5 Hz` (`6–30` breaths/min physiological band).
- **Causal `125 Hz -> 50 Hz` Resampling (`2:5` ratio):** `2x` zero-stuffing (`2.0 * x` at `250 Hz`), causal 4th-order Butterworth low-pass (`20.0 Hz`, `sosfilt`), and `5x` decimation (`[::5]`), yielding exact `1,500` samples per `30s` window (`5s` stride) with zero future sample access.
- **Per-Window SQI Gate (`SQI >= 0.70`):** Rejects sensor detachments (NaN ratio `> 10%` or flatline `std < 1e-4`) and severe motion spikes (`|z| > 5.0` outlier fraction).
- **Ground-Truth Instability & Drift Labels:** Derived per `30s` window from `1 Hz` reference numerics (`HR`, `RESP`, `SpO2`), triggering positive (`1`) when any valid vital breaches clinical thresholds (`SpO2 < 92%`, `HR > 105` or `< 50 bpm`, `RR > 22` or `< 10 /min`) or drifts significantly from the patient's causal initial 60s baseline (`|dHR| >= 12 bpm`, `dRR >= +4 /min`, `dSpO2 <= -3%`).

### 3.2 Edge Model Architecture (`TCNEdge`)
- **Input Tensor:** `[Batch=1, Channels=3 (ECG, PPG, RESP), Length=1500]` (`float32`).
- **Backbone:** 4-block **Depthwise-Separable Dilated 1D Temporal Convolutional Network** with exponential dilations `d = [1, 2, 4, 8]`, residual skip connections, `GroupNorm`, and Global Average Pooling (~120K–250K parameters).
- **Quantization & Calibration:** Exported from PyTorch to ONNX `FP32 -> FP16 -> INT8` (`< 500 KB`), calibrated via post-hoc **Temperature Scaling** on the held-out validation cohort (`val`), and benchmarked honestly against a classical Random Forest feature baseline (`benchmarks/results.json`).

### 3.3 Core Data Contracts (TypeScript / JSON)

```json
{
  "TelemetryWindow": {
    "window_id": "bidmc01_w0042",
    "timestamp_sec": 210,
    "mode": "physionet_replay | webcam_rppg",
    "sqi_score": 0.94,
    "vitals_summary": {
      "hr_bpm": 108.4,
      "hr_delta_baseline": 18.2,
      "hrv_rmssd_ms": 19.5,
      "rr_bpm": 24.1,
      "spo2_pct": 93.0
    }
  },
  "EdgeInferenceOutput": {
    "instability_prob": 0.84,
    "autonomic_stress_index": 76.5,
    "drift_state": "NORMAL | WATCH | ESCALATE",
    "channel_attribution": { "ecg": 0.25, "ppg": 0.45, "resp": 0.30 },
    "edge_metrics": {
      "backend": "webgpu | wasm",
      "inference_ms": 2.4,
      "model_size_kb": 312,
      "precision": "INT8"
    }
  },
  "ClinicalBriefResponse": {
    "headline": "Progressive tachycardic and tachypneic drift over 4.5 min",
    "sbar": {
      "situation": "Sustained instability probability (0.84) confirmed at t=210s.",
      "background": "Baseline HR 90 bpm, RR 16 /min; SpO2 declined from 97% to 93%.",
      "assessment": "Rising cardiopulmonary load driven primarily by PPG (45%) and RESP (30%).",
      "recommendation": "Verify pulse oximetry probe placement and review bedside cardiopulmonary status."
    },
    "evidence_windows": ["bidmc01_w0038", "bidmc01_w0040", "bidmc01_w0042"],
    "disclaimer": "Research decision-support prototype; not cleared for clinical diagnosis."
  }
}
```

---

## 4. Architecture Decision Records (ADRs)

### ADR-001: Causal IIR Filtering (`sosfilt`) vs. Zero-Phase Filtering (`filtfilt`)
- **Context:** Offline ML pipelines frequently apply `scipy.signal.filtfilt` for zero-phase distortion. However, `filtfilt` runs a forward pass followed by a backward pass across the full signal buffer, leaking future samples into the present.
- **Decision:** Mandate strictly causal Second-Order Sections (`scipy.signal.sosfilt` initialized with `sosfilt_zi`) in both Python dataset generation and client-side TypeScript DSP.
- **Alternatives Considered:** `filtfilt` (non-causal; impossible in real-time streaming) or high-tap symmetric FIR filters (introduces excessive group delay on `0.1–0.5 Hz` respiration).
- **Consequences:** Preserves exact offline-to-online parity with wearable MCUs and live webcam rPPG, at the minor cost of a small, deterministic causal phase lag (~0.5–0.8s on respiration).

### ADR-002: Dilated Depthwise-Separable 1D-TCN vs. Sequence Transformers
- **Context:** Each `30s` window at `50 Hz` has `1,500` time steps across `3` channels and must execute in `< 10 ms` p95 inside a browser tab with `< 500 KB` weights.
- **Decision:** Use a 4-block dilated depthwise-separable `1D-TCN` (`d = [1, 2, 4, 8]`) with `GroupNorm` and Global Average Pooling.
- **Alternatives Considered:** Patch/vanilla Transformers (`O(L^2)` attention memory and poor `INT8` calibration on small `53`-patient cohorts) or LSTMs/GRUs (sequential hidden-state steps serialize poorly on WebGPU).
- **Consequences:** `O(L)` parallel convolutional execution, low parameter count (`~120K–250K`), hardware-friendly `INT8` static/dynamic quantization, and crisp receptive-field coverage across multi-beat cardiac and respiratory cycles.

### ADR-003: Subject-Disjoint Patient-Level Splits vs. Window-Level Random Splits
- **Context:** Sliding `30s` windows with a `5s` stride overlap by `83.3%`. Random window splitting leaks patient-specific ECG morphology and baseline vital signatures into validation and test sets, artificially inflating AUROC.
- **Decision:** Enforce strict patient-level `70 / 15 / 15` splits (`37` train / `8` val / `8` test) stratified by patient instability prevalence (`seed=42`) with programmatic disjointness assertions.
- **Alternatives Considered:** Random window splitting (rejected due to severe leakage) or unstratified patient shuffle (risks skewed positive rates in `8`-patient `val`/`test` splits).
- **Consequences:** Honest out-of-subject generalization metrics and realistic variance across held-out patients.

### ADR-004: Hysteresis Drift State Machine vs. Single-Window Threshold Alerts
- **Context:** ICU and wearable telemetry contain transient ectopic beats, coughs, and brief posture shifts. Firing an alert whenever a single `5s` stride crosses `p >= 0.50` causes severe clinician alert fatigue.
- **Decision:** Gate escalations behind a 3-state hysteresis state machine (`NORMAL -> WATCH -> ESCALATE`) requiring consecutive elevated-risk high-SQI windows (e.g., `>= 2` windows at `p >= 0.55` for `WATCH`, `>= 3` consecutive windows at `p >= 0.70` for `ESCALATE`, with a lower recovery threshold `p < 0.45` to exit).
- **Alternatives Considered:** Raw single-window probability thresholding (noisy, high false-positive rate) or long moving averages (delays true acute drift detection).
- **Consequences:** Eliminates single-window flicker while keeping detection latency within `10–15 seconds` of sustained physiological drift.

### ADR-005: Client-Side INT8 WebGPU/WASM Inference vs. Cloud Server Inference
- **Context:** Streaming continuous `50–125 Hz` physiological waveforms to a central inference cluster introduces network latency, server GPU scaling overhead, and severe PHI/privacy exposure.
- **Decision:** Execute all continuous DSP, SQI gating, and `INT8` `1D-TCN` inference strictly inside the user's browser via **ONNX Runtime Web** (WebGPU primary, WASM SIMD fallback) in a zero-server-inference architecture.
- **Alternatives Considered:** Server-side PyTorch/Triton inference endpoints (requires streaming raw biometric waveforms off-device and incurs continuous compute infrastructure).
- **Consequences:** Zero raw waveform egress, deterministic `< 10 ms` local inference latency without network jitter, and static edge hosting; requires careful `< 500 KB` model compression and browser capability fallbacks.

---

## 5. Failure Modes & Fallbacks

| Failure Mode | Detection Signal | Automated Fallback Behavior |
| :--- | :--- | :--- |
| **WebGPU Unavailable / Blocked** | `navigator.gpu` undefined or ORT WebGPU init throws | Transparently fall back to **ONNX Runtime Web WASM (SIMD)** provider; log active backend in `EdgeChipPanel`. |
| **Sensor Detach / Severe Motion** | Per-window `SQI < 0.70` (flatline, NaN dropout `> 10%`, or `> 5σ` spike density) | Suppress `TCNEdge` inference for that window, hold prior hysteresis state with decay, and display a `DEGRADED_SQI` sensor warning. |
| **Webcam rPPG Lighting / Face Loss** | MediaPipe Face Mesh confidence drop or ROI saturation | Pause POS pulse extraction, flag `LOW_CONFIDENCE_ROI`, and allow instant toggle back to `PhysioNet Replay` mode. |
| **Incomplete Vital Numerics** | Missing channel in reference numerics (e.g., `bidmc19` absent `SpO2`) | Dataset builder falls back to valid subset (`HR` + `RESP` or `HR` + `SpO2`); runtime UI renders `"N/A"` without breaking layout. |
| **SBAR Brief Endpoint Timeout / Offline** | Network error or latency `> 5s` on `ESCALATE` trigger | Fall back to deterministic on-device structured SBAR template populated directly from `vitals_summary` and `channel_attribution`. |

---

## 6. On-Device Privacy & PHI Boundary

Vagalis enforces **Privacy by Architecture** through a strict one-way data-minimization trust boundary:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    CLIENT DEVICE / BROWSER SANDBOX                      │
│                                                                         │
│  • Raw Webcam Video Frames (RGB)                                        │
│  • Raw 125 Hz & 50 Hz Waveforms (ECG, PPG, RESP)                        │
│  • Intermediate DSP Buffers & Ring Windows                              │
│  • ONNX Runtime Web INT8 Inference & Attribution Tensors                │
│                                                                         │
│  ─────────────────── STRICT TRUST BOUNDARY (0 B RAW) ────────────────── │
│  Only upon ESCALATE state transition, emit de-identified JSON:          │
│    { window_id[], timestamp_sec, sqi_score, vitals_summary,             │
│      instability_prob, drift_state, channel_attribution }               │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   CLINICAL BRIEF LAYER (STATELESS)                      │
│  • Receives zero raw waveforms, zero video/images, zero patient PII     │
│  • Synthesizes structured 15s SBAR JSON referencing window_id[]         │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Zero Persistent Biometric Storage:** No raw waveforms or facial video frames are ever persisted to external servers or object stores.
- **Evidence Traceability Without Exposure:** The brief generator references opaque `window_id` tokens (e.g., `bidmc01_w0042`); the browser resolves those tokens back to local ring-buffer waveforms strictly on-device when a clinician clicks an evidence marker.
