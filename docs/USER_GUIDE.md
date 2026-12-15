# Vagalis User Guide

Welcome to **Vagalis** — a browser-based physiological monitoring prototype that tracks cardiopulmonary and autonomic drift directly on your device without sending raw waveforms or video to any backend server.

> **Research Notice:** Vagalis is an open-source research and engineering prototype evaluated on the PhysioNet BIDMC cohort. It is not FDA-cleared and should not be used for clinical diagnosis or patient care.

---

## What You Are Looking At

Every screen in the dashboard answers three simple questions:

1. **What are the body's signals doing right now?** (Left waveform monitor: `Lead II ECG` in green, `Pleth PPG` pulse wave in cyan, and `Respiration` in violet.)
2. **Is an early physiological shift emerging?** (Right triage card: `NORMAL`, `WATCH`, or `ESCALATE`, plus a 15-second plain-language **SBAR** summary.)
3. **Is everything actually staying private and fast on-device?** (Bottom-left chip telemetry panel: sub-10 ms local inference time, `224.5 KB` quantized model footprint, and `0 Bytes` raw waveform upload.)

---

## Try This in 30 Seconds

Follow these three steps in **ICU Replay (Unseen Test Cohort)** mode using real recordings from patients our AI model never saw during training:

1. **Watch an Early Drift Transition (`bidmc24`):**
   Click **`bidmc24 (Transitioning)`** in the top patient selector and set playback speed to **`10x`**. As the signals scroll, notice how the Instability Probability climbs until the hysteresis state machine moves from **NORMAL** → **WATCH** (at `t=335s`) → **ESCALATE** (at `t=340s`).
2. **Jump to Clickable Evidence:**
   In the **15s SBAR Brief** card on the right, click any highlighted **`window_id`** button (for example, `bidmc24_w0068`). The monitor pauses at that exact 30-second window and outlines the shaded anomaly band directly on the traces.
3. **Compare Stable vs. High-Risk & Live Camera Mode:**
   Switch to **`bidmc51 (Stable)`** or **`bidmc40 (High-Risk)`** to compare normal sinus rhythm against persistent tachycardia, or click **`Live Webcam rPPG`** in the top-right toggle to measure your own live pulse wave, heart rate, and HRV directly from webcam skin-light changes.

---

## Input Modes Explained

### 1. ICU Replay (Unseen Test Cohort)
- Plays continuous 50 Hz recordings from three held-out PhysioNet BIDMC patients (`bidmc51`, `bidmc24`, `bidmc40`).
- Every 5 seconds, the browser feeds a causal 30-second slice (`3 channels × 1,500 samples`) into our `224.5 KB` INT8 neural network (`TCNEdge`) running inside WebAssembly SIMD.

### 2. Live Webcam rPPG
- Uses only your browser's local camera stream (`navigator.mediaDevices.getUserMedia`). Video frames never leave your computer.
- The **Plane-Orthogonal-to-Skin (POS)** algorithm reads subtle color absorption variations inside the forehead/cheek target box, isolates the cardiac pulse wave from ambient brightness shifts, and computes live Heart Rate (bpm), HRV (RMSSD), Respiration Rate, and Signal Quality Index (`SQI`).
- Keep your face evenly lit and relatively steady for ~30 seconds while the neural buffer fills.

---

## Plain-English Metric Glossary

- **SQI Gate (Signal Quality Index, 0.00–1.00):** Measures how clean the waveform is. If SQI falls below **`0.70`** (due to sensor slip, flatline, or heavy movement), risk escalation pauses automatically (`DEGRADED SQI`) so noisy glitches do not trigger false alarms.
- **Hysteresis State Machine:** Instead of alarming on a single brief spike, Vagalis requires sustained confirmation:
  - **WATCH (Amber):** At least **2 consecutive high-quality windows** with instability probability $\ge 55\%$.
  - **ESCALATE (Red):** At least **3 consecutive high-quality windows** with instability probability $\ge 70\%$.
  - **Recovery:** Steps down only after **2 consecutive calm windows** drop below **$45\%$**.
- **INT8 Edge AI & Inference Latency:** Compressing our neural network weights to 8-bit integers shrinks the file to **`224.5 KB`** and allows your browser to evaluate 30 seconds of multi-channel waveforms in roughly **`1–2 ms`**.
- **3-Channel Attribution (`ECG` / `PPG` / `RESP`):** Shows which signal channel contributed most to the risk score at any moment.
- **SBAR Brief (`Situation · Background · Assessment · Recommendation`):** A concise hospital-standard summary synthesized strictly from compact numbers and trend shifts—never raw waveforms—linked to clickable `window_id` timestamps for human verification.
- **0 Bytes Raw Biometrics Egress:** Raw waveforms and camera frames exist strictly inside your browser's memory and are never transmitted over the network.
