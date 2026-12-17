# Vagalis

**Edge-first human physiological digital twin for real-time cardiopulmonary & autonomic drift prediction in the browser, paired with a verifiable 15-second SBAR clinical brief.**

Vagalis is built on a **zero-server-inference architecture**: continuous multi-signal DSP, signal-quality gating, and quantized temporal deep learning (`INT8` ONNX via WebGPU / WASM) execute strictly client-side, keeping raw biometric waveforms 100% on-device while escalating structured, evidence-linked clinical summaries only when sustained physiological drift occurs.

> **Research Disclaimer:** Vagalis is an open-source research and engineering prototype for edge physiological modeling. It is not a medical device and is not cleared for clinical diagnosis.

![Vagalis Client-Side Edge Physiological Monitor — ESCALATE State](docs/assets/vagalis-dashboard.png)
*Live client-side `ONNX INT8` inference on unseen test patient `bidmc24` (`t=350s`, `p95=1.70 ms`), showing hospital ICU lead traces (`ECG`, `PPG`, `RESP`), `WATCH -> ESCALATE` anomaly highlight bands, `0 Bytes` raw telemetry egress, and clickable `window_id` SBAR citations.*

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph ACQ["1. Signal Acquisition (Client-Side)"]
        A1["PhysioNet BIDMC Replay (ECG + PPG + Resp @ 125 Hz)"]
        A2["Live Webcam rPPG (Browser Camera -> POS Algorithm)"]
    end

    subgraph DSP["2. Causal On-Device DSP & SQI Gate"]
        B1["Causal Butterworth Bandpass (sosfilt + sosfilt_zi)"]
        B2["Causal Anti-Aliased Resampler (125 Hz -> 50 Hz)"]
        B3["Signal Quality Index (SQI >= 0.70) Gate"]
    end

    subgraph EDGE["3. Client-Side Edge Inference (ONNX Runtime Web)"]
        C1["WebGPU / WASM Runtime"]
        C2["INT8 Multi-Scale 1D-TCN (< 500 KB)"]
        C3["Edge Telemetry Profiler (p95 Latency, Footprint, FPS)"]
    end

    subgraph CLIN["4. Verifiable Triage & SBAR Layer"]
        D1["Hysteresis Drift State Machine (NORMAL / WATCH / ESCALATE)"]
        D2["SBAR Clinical Brief (De-identified Trend Deltas Only)"]
        D3["Clinician View (15s SBAR + Clickable Window Evidence)"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2 --> B3 --> C1 --> C2 --> D1
    C1 --> C3 --> D3
    D1 -->|"Escalate on sustained drift"| D2 --> D3
    D1 --> D3
```

---

## Core Engineering Pillars

1. **Hardware-Realistic Causal DSP (`sosfilt` Only)**
   Zero-phase filtering (`filtfilt`) peeks into future samples and cannot run on streaming wearable silicon. Vagalis strictly uses causal Second-Order Sections (`scipy.signal.sosfilt` with `sosfilt_zi` steady-state initialization) and causal anti-aliased `125 Hz -> 50 Hz` downsampling so offline training matches real-time client execution.
2. **Subject-Disjoint Clinical Validation**
   Trained and evaluated on **open-source clinical datasets** (PhysioNet BIDMC ICU cohort: `bidmc01`–`bidmc53`) using strict patient-level stratified `70 / 15 / 15` splits (`37` train / `8` val / `8` test). Windows from the same subject never cross split boundaries.
3. **Quantized Edge Inference & Calibration Pareto Analysis**
   Benchmarks a classical Random Forest baseline against a lightweight depthwise-separable 1D-TCN (`TCNEdge`, `[1, 3, 1500]` input) across `FP32 -> FP16 -> INT8` ONNX exports, measuring AUROC, AUPRC, Brier calibration score (with temperature scaling), model footprint (`< 500 KB`), and client-side latency (`< 10 ms` p95).
4. **On-Device Privacy & Verifiable SBAR Escalation**
   Raw physiological waveforms never leave the browser. Only de-identified aggregate trend deltas, `window_id` anchors, and `sqi_score` metadata cross the boundary into the SBAR brief layer, with every clinical statement linked back to exact waveform windows.

---

## Quickstart (Phase 1 & Phase 2: Data DSP, Training & Quantization)

### 1. Environment Setup
```bash
git clone https://github.com/hydervali-yalamkur/vagalis.git
cd vagalis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Single-Record Causal DSP Diagnostic (`bidmc01`)
Streams `bidmc01` (`125 Hz` ECG, PPG/PLETH, and Respiration) from PhysioNet, runs causal Butterworth filtering + SQI gating, and generates a Raw vs. Filtered diagnostic plot:
```bash
python ml/data/ingest_and_filter.py --record bidmc01
```
Outputs:
- `ml/data/processed/bidmc01_processed.npz`
- `ml/data/processed/bidmc01_dsp_diagnostic.png`

### 3. Full 53-Patient Cohort Dataset (`50 Hz`, Subject-Disjoint Splits)
Processes all 53 BIDMC patients (`bidmc01`–`bidmc53`) with causal `125 Hz -> 50 Hz` downsampling (`1,500` samples per `30s` window), per-window SQI gating (`>= 0.70`), ground-truth HR/RR/SpO2 instability & drift labeling, and strict patient-level stratified splits:
```bash
python ml/data/build_dataset.py
```
Outputs under `ml/data/processed/`:
- `vagalis_50hz_{train,val,test}.npz`
- `dataset_summary.json`

### 4. Baseline, Edge TCN Training, Calibration & ONNX Quantization
Trains the classical Random Forest baseline, trains the `40,437`-parameter causal `TCNEdge` with validation-set Temperature + Bias calibration, exports `FP32` / `FP16` / `INT8` ONNX graphs, and benchmarks all models on the unseen `8`-patient `test` cohort:
```bash
python ml/models/baseline_rf.py
python ml/train.py
python ml/quantize_export.py
python ml/evaluate_pareto.py
```

---

## Model & Quantization Benchmark

Evaluated on the strictly subject-disjoint held-out test split (`8` patients: `bidmc09`, `bidmc24`, `bidmc27`, `bidmc33`, `bidmc36`, `bidmc37`, `bidmc40`, `bidmc51`; `728` windows, `29.95%` positive rate) using `ONNX Runtime 1.32.0` (`CPUExecutionProvider`, `intra_op_threads=1`) on Apple Silicon `arm64`. All metrics are sourced verbatim from [`benchmarks/results.json`](benchmarks/results.json).

| Model / Precision | Artifact Size (KB) | p50 / p95 Edge Latency (ms) | AUROC | AUPRC | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (Feature Baseline, 53 causal features) | 3,968.8 | 7.18 / 7.28 | 0.8959 | 0.7809 | 0.1212 | 0.1247 |
| `TCNEdge` (ONNX FP32, calibrated) | 229.6 | 0.33 / 0.66 | 0.9244 | 0.8521 | 0.1043 | 0.0747 |
| `TCNEdge` (ONNX FP16, calibrated) | 178.9 | 0.39 / 0.50 | 0.9244 | 0.8521 | 0.1043 | 0.0749 |
| **`TCNEdge` (ONNX INT8, static QDQ)** | **224.5** | **0.36 / 0.39** | **0.9262** | **0.8503** | **0.1009** | **0.0693** |

- **Edge SLO Verification:** `TCNEdge` (`INT8`) clears the `< 500 KB` footprint target at **`224.5 KB`** (`17.7x` smaller than Random Forest) and the `< 10 ms` p95 latency target at **`0.39 ms`** (`18.7x` faster p95 than Random Forest), with `test` autonomic stress index MAE of **`6.91`** (`0–100` scale) and mean modality attribution of **`27.8%` ECG / `49.5%` PPG / `22.3%` RESP**.

![Vagalis Phase 2 Pareto Benchmark](benchmarks/pareto_benchmark.png)

---

## Documentation & License

- **User Guide (Quickstart & Plain-English Reference):** [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- **System Design, SLOs, ADRs & Privacy Boundary:** [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)
- **License:** [MIT License](LICENSE) — Copyright (c) 2026 Hydervali Yalamkur
