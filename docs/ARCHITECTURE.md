# Vagalis — End-to-End System Design, HLD, LLD & Research Blueprint

**Goal:** Build a \$0-cost, edge-first human physiological digital twin that predicts cardiopulmonary and autonomic drift directly on-device (in-browser via WebGPU/WASM), paired with a verifiable 15-second clinical brief for doctors.

## 1. Problem Statement & Research Angle

### The Real-World Gap

1. **Wearables drown clinicians in raw data:** Continuous biosensors (PPG, ECG, respiration) generate millions of data points per patient, causing severe **alert fatigue** for doctors who have 5–7 minutes per encounter.

2. **Cloud-only AI breaks on real physiology:** Streaming 125–250 Hz raw waveforms to cloud servers creates high latency, high compute cost, and major patient-privacy risks.

3. **The Missing Bridge:** Future health hardware relies on **on-chip / edge intelligence**—tiny, quantized models running continuously on-device that only escalate structured, verifiable clinical evidence when a patient's trajectory genuinely drifts.

### Publishable Research Angle (arXiv / IEEE EMBC / ML4H Workshop)

Most academic papers benchmark large FP32 deep-learning models on cloud GPUs using static accuracy. Very few measure what happens when those models are **compressed for edge/wearable chips**:

* **Core Research Question:** *How does post-training INT8 quantization of lightweight temporal models affect early-warning lead time, probability calibration (Brier score), and inference latency on noisy multi-signal physiological waveforms?*

* **Deliverable Contribution:** A reproducible, open-source benchmark comparing **FP32 vs. FP16 vs. INT8** across accuracy, calibration, memory footprint (KB/MB), and browser/edge latency (ms), plus an open-source clinical triage interface.

## 2. High-Level Design (HLD)

```
flowchart LR
    subgraph ACQ["1. Signal Acquisition (Dual Mode)"]
        A1["PhysioNet Replay Engine (ECG + PPG + Resp @ 125 Hz)"]
        A2["Live Webcam rPPG (Browser Camera -> POS Algorithm)"]
    end

    subgraph DSP["2. On-Device DSP & Quality Gate"]
        B1["Bandpass & Notch Filtering"]
        B2["Signal Quality Index (SQI) Gate"]
        B3["Sliding Window Tensorizer (30s window, 5s stride)"]
    end

    subgraph EDGE["3. Quantized Edge Inference (In-Browser)"]
        C1["ONNX Runtime Web (WebGPU / WASM)"]
        C2["INT8 Multi-Scale 1D-TCN (< 500 KB)"]
        C3["Edge Telemetry Profiler (ms latency, RAM, FPS)"]
    end

    subgraph CLIN["4. Doctor Triage & Copilot Layer"]
        D1["Drift State Machine (Sustained Anomaly Trigger)"]
        D2["Free-Tier LLM Clinical Brief (De-identified Features Only)"]
        D3["Clinician Dashboard (15s SBAR + Clickable Waveform Evidence)"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2 --> B3 --> C1 --> C2 --> D1
    C1 --> C3 --> D3
    D1 -->|"Trigger only on sustained drift"| D2 --> D3
    D1 --> D3

```

### Key Architectural Principles

* **Privacy by Architecture:** Raw biometric waveforms **never leave the user's browser/device**. The LLM clinical layer receives only compact, de-identified statistical summaries (e.g., trend deltas, HRV drop %, respiratory rate slope, and timestamps).

* **Zero Server GPU Cost (\$0):** All continuous ML inference runs on the viewer's device via ONNX Runtime Web (WebGPU with WASM fallback).

* **No Black-Box Hallucinations:** Every sentence in the doctor's clinical brief links directly to the exact waveform window and physiological feature that triggered it.

## 3. Low-Level Design (LLD)

### 3.1 Repository Structure (Monorepo)

```
vagalis/
├── docs/
│   ├── ARCHITECTURE.md          # This HLD/LLD blueprint
│   └── RESEARCH_NOTES.md        # Paper outline, hypotheses, ablation tables
├── ml/
│   ├── data/
│   │   ├── download_physionet.py # Pulls BIDMC PPG & Respiration / PTB-XL
│   │   └── preprocess.py         # Bandpass filters, SQI gating, windowing
│   ├── models/
│   │   ├── tcn_edge.py           # Lightweight Multi-Scale 1D-TCN (PyTorch)
│   │   └── baseline_rf.py        # Classical ML baseline for honest comparison
│   ├── train.py                  # Training loop (Colab/Kaggle free GPU)
│   ├── quantize_export.py        # PyTorch -> ONNX FP32 -> FP16 -> INT8
│   └── evaluate_pareto.py        # AUROC, AUPRC, Brier Score, Latency, Size
├── web/                          # Next.js / Vite + TypeScript (Vercel free)
│   ├── src/
│   │   ├── dsp/                  # Client-side JS/TS signal filters & rPPG (POS)
│   │   ├── runtime/              # ONNX Runtime Web loader + latency profiler
│   │   ├── components/
│   │   │   ├── WaveformCanvas.tsx    # 60fps Canvas/WebGL multi-lead plotter
│   │   │   ├── EdgeChipPanel.tsx     # Live ms latency, model KB, privacy badge
│   │   │   └── DoctorBriefCard.tsx   # SBAR brief + clickable evidence markers
│   │   └── api/
│   │       └── clinicalBrief.ts      # Free-tier LLM call (structured JSON)
└── benchmarks/
    └── results.json              # Reproducible FP32 vs FP16 vs INT8 metrics

```

### 3.2 Signal Processing Pipeline (DSP Specs)

* **Primary Dataset:** PhysioNet **BIDMC PPG and Respiration Dataset** (53 eight-minute recordings from ICU patients, synchronized ECG, PPG, and impedance pneumography respiration sampled at **125 Hz**, plus ground-truth HR, RR, SpO2).

* **Filtering:**

  * **ECG:** 4th-order Butterworth bandpass `0.5 – 40 Hz` + 60 Hz notch.

  * **PPG:** 4th-order Butterworth bandpass `0.5 – 8 Hz` (isolates cardiac pulse wave, strips DC drift and high-frequency motion noise).

  * **Respiration:** 4th-order Butterworth bandpass `0.1 – 0.5 Hz` (6–30 breaths/min physiological band).

* **Signal Quality Index (SQI) Gate:** Rejects or flags windows with flatline saturation, clipping, or motion variance > 3σ so the ML model never fires false alarms on a loose sensor.

* **Windowing:** `30-second` sliding window (`30 * 125 = 3,750` samples per channel, downsampled to `50 Hz` -> `1,500` samples for ultra-fast edge inference) with a `5-second` stride.

* **Live Webcam rPPG Mode (No Hardware):** Extracts mean RGB values from a forehead/cheek ROI (using MediaPipe Face Mesh in-browser) at 30 fps and applies the **Plane-Orthogonal-to-Skin (POS)** algorithm to recover clean pulse waveforms, HR, and HRV in real time.

### 3.3 Edge Model Architecture (`TCNEdge`)

* **Input Tensor:** `[Batch=1, Channels=3 (ECG/PPG/Resp), Length=1500]`

* **Backbone:** 4-block **Depthwise-Separable Dilated 1D Temporal Convolutional Network (1D-TCN)** with dilations `d = [1, 2, 4, 8]`, residual connections, GroupNorm, and Global Average Pooling.

* **Parameter Count:** \~120K–250K parameters.

* **Quantized Footprint:** `< 400 KB` in INT8 ONNX (small enough to fit inside L2 cache or a real wearable MCU/NPU).

* **Outputs:**

  1. `instability_prob` (`float32` in `[0, 1]`): Calibrated probability of physiological drift (via temperature scaling).

  2. `autonomic_stress_index` (`float32` in `[0, 100]`): Continuous composite score.

  3. `channel_attribution` (`float32[3]`): Relative contribution of ECG, PPG, and Respiration so the UI highlights *which* signal drove the alert.

### 3.4 Core Data Contracts (TypeScript / JSON)

```
{
  "TelemetryWindow": {
    "window_id": "w_0042",
    "timestamp_sec": 210,
    "mode": "physionet_replay | webcam_rppg",
    "sqi_score": 0.94,
    "vitals_summary": {
      "hr_bpm": 108.4,
      "hr_delta_5m": "+18.2",
      "hrv_rmssd_ms": 19.5,
      "rr_bpm": 24.1,
      "spo2_pct": 93.0
    }
  },
  "EdgeInferenceOutput": {
    "instability_prob": 0.84,
    "drift_state": "NORMAL | WATCH | ESCALATE",
    "channel_attribution": { "ecg": 0.25, "ppg": 0.45, "resp": 0.30 },
    "edge_metrics": {
      "backend": "webgpu",
      "inference_ms": 2.4,
      "model_size_kb": 312,
      "precision": "INT8"
    }
  },
  "ClinicalBriefResponse": {
    "headline": "Progressive tachycardic + tachypneic drift over 4.5 min",
    "sbar": {
      "situation": "Sustained physiological instability score (0.84) triggered at t=210s.",
      "background": "Baseline HR 90 bpm, RR 16 bpm; SpO2 trending down from 97% to 93%.",
      "assessment": "Autonomic stress and cardiopulmonary load rising concurrently (PPG 45%, Resp 30%).",
      "recommendation": "Verify pulse oximetry placement and review bedside cardiopulmonary status."
    },
    "evidence_windows": ["w_0038", "w_0040", "w_0042"],
    "disclaimer": "Research decision-support prototype; not FDA-cleared for clinical diagnosis."
  }
}

```

## 4. Technical Glossary (Interview-Ready)

| Term | Plain-English Meaning | Why It Matters Here | 
| ----- | ----- | ----- | 
| **PPG** | Photoplethysmography — measuring blood volume changes using light (how Whoop & Apple Watch measure heart rate). | Core wearable signal in our pipeline. | 
| **rPPG** | Remote PPG — extracting pulse from tiny, invisible facial skin-color changes via a normal webcam. | Lets anyone test your app live with \$0 hardware. | 
| **HRV (RMSSD)** | Heart Rate Variability — millisecond variation between heartbeats; reflects autonomic nervous system stress/recovery. | Drops early when the body is under hidden stress. | 
| **DSP & Bandpass Filter** | Digital Signal Processing that removes noise outside human biological frequencies. | Real sensor data is messy; ML fails without clean DSP. | 
| **SQI** | Signal Quality Index — a score (0–1) measuring if a sensor reading is clean or corrupted by motion. | Prevents false alarms (the #1 reason doctors ignore alerts). | 
| **1D-TCN** | 1D Temporal Convolutional Network — uses dilated convolutions to read long time-series fast in parallel. | Much lighter and faster on edge chips than giant Transformers. | 
| **INT8 Quantization** | Shrinking model weights from 32-bit floats to 8-bit integers (4x smaller, 2–4x faster). | Core skill for edge AI, wearable, and chip engineering roles. | 
| **ONNX Runtime Web** | Runs trained ML models directly inside a browser using WebGPU or WebAssembly. | Simulates an on-device NPU chip with \$0 cloud GPU cost. | 
| **Calibration (Brier Score)** | Measures whether a model's "80% risk" actually happens 80% of the time. | Critical in medicine—overconfident models are dangerous. | 
| **SBAR** | Situation, Background, Assessment, Recommendation — the universal shorthand doctors and nurses use. | Makes your UI feel built *for* clinicians, not engineers. | 

## 5. 14-Day Build, LinkedIn & Research Roadmap

### Build Phases

1. **Phase 1 (Days 1–3) — Data & DSP:** Download BIDMC dataset, build Python bandpass + SQI pipeline, generate labeled drift windows.

2. **Phase 2 (Days 4–6) — Model & Quantization:** Train `TCNEdge` on Colab/Kaggle free GPU, compare against a classical Random Forest baseline, export FP32 / FP16 / INT8 ONNX models, and record the full Pareto benchmark table.

3. **Phase 3 (Days 7–10) — Interactive Web Edge App:** Build the 60fps waveform canvas, plug in ONNX Runtime Web + Edge Chip Latency panel, add live Webcam rPPG mode, and connect the SBAR clinical brief.

4. **Phase 4 (Days 11–14) — Launch, Outreach & Paper Draft:** Deploy free on Vercel, record a 60-second demo video, publish your LinkedIn series, cold-DM hiring managers/founders, and draft a 4–6 page arXiv technical report from your benchmark results.

### LinkedIn Build-in-Public Series (4 Posts)

* **Post 1 (Day 3):** *"Why wearable dashboards fail doctors—and how I'm building a \$0 edge-AI physiological twin in 14 days."* (Share the HLD diagram).

* **Post 2 (Day 6):** *"I shrunk a clinical time-series model to <400 KB in INT8 ONNX—here is the honest accuracy vs. latency benchmark."* (Share the Pareto chart).

* **Post 3 (Day 10):** *60-second screen recording* of the live webcam rPPG + edge latency meter + SBAR doctor brief working in-browser.

* **Post 4 (Day 14):** Full open-source launch + GitHub link + arXiv technical report link.