# Vagalis — 14-Day Build & Launch Tracker

## Phase 1: Data Ingestion & Causal DSP (Days 1–3)
- [x] Set up `.venv` and install `requirements.txt`
- [x] Run `ml/data/ingest_and_filter.py --record bidmc01` and inspect diagnostic plot
- [ ] Initialize Git and push Commit #1 to GitHub (`vagalis`)
- [ ] Scale ingestion to all 53 BIDMC patients with patient-level (subject-disjoint) train/val/test splits
- [ ] Generate physiological drift labels from ground-truth HR, RR, and SpO2 trajectories
- [ ] Publish **LinkedIn Post #1** (HLD + real cleaned ICU waveform visual)

## Phase 2: Edge Model, Quantization & Pareto Benchmark (Days 4–6)
- [ ] Train classical Random Forest baseline (`ml/models/baseline_rf.py`)
- [ ] Train lightweight Multi-Scale 1D-TCN (`ml/models/tcn_edge.py`) on Google Colab GPU
- [ ] Apply Temperature Scaling calibration (compute AUROC, AUPRC, Brier Score)
- [ ] Export ONNX FP32 → FP16 → INT8 (`< 400 KB`) and log Pareto results to `benchmarks/results.json`
- [ ] Publish **LinkedIn Post #2** (INT8 quantization vs. latency & calibration benchmark chart)

## Phase 3: Browser Edge App & Live Webcam rPPG (Days 7–10)
- [ ] Scaffold `web/` (Vite + React + TypeScript)
- [ ] Build 60fps multi-lead waveform canvas + Edge Chip Latency telemetry panel
- [ ] Integrate ONNX Runtime Web (WebGPU / WASM fallback) + hysteresis drift state machine
- [ ] Add Live Webcam rPPG mode (MediaPipe Face Mesh + POS algorithm)
- [ ] Wire event-triggered 15-second SBAR Clinical Brief with clickable waveform timestamps
- [ ] Publish **LinkedIn Post #3** (60-second live demo video)

## Phase 4: Launch, Outreach & Research Report (Days 11–14)
- [ ] Deploy live app for \$0 on Vercel
- [ ] Cold-DM 20–30 Staff Engineers, AI leads, and YC founders with live demo URL
- [ ] Draft 4–6 page arXiv technical report from reproducible `benchmarks/results.json`
- [ ] Publish **LinkedIn Post #4** (Open-source launch + GitHub + technical report)
