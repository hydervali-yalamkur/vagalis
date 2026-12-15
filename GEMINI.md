# GEMINI.md — Vagalis Project Brain

You are the local coding partner for **Vagalis**: a \$0-cost, edge-first human physiological digital twin that predicts cardiopulmonary and autonomic drift directly in the browser (ONNX Runtime Web / WebGPU), paired with a verifiable 15-second SBAR clinical brief for doctors.

## Hard Constraints (Never Violate)
1. **\$0 Budget:** Only free, open-source tools, datasets (PhysioNet BIDMC), free hosting (Vercel/GitHub Pages), and free-tier Colab GPUs. Never introduce paid cloud services or paid APIs.
2. **Causal DSP Only:** Never use zero-phase filtering (`scipy.signal.filtfilt`) in production or evaluation pipelines—always use causal filtering (`sosfilt` with state initialization) so offline Python matches real-time wearable hardware.
3. **Subject-Disjoint Splits:** Always split train/val/test by **patient/record ID** (`bidmc01`..`bidmc53`), never by random windows, to guarantee zero data leakage.
4. **Privacy by Architecture:** Raw biometric waveforms stay 100% client-side. Only compact, de-identified trend metrics and `window_id` metadata may be sent to the clinical brief LLM.
5. **No Fake Metrics:** Never hardcode or fabricate accuracy, latency, or benchmark numbers. Every number in `benchmarks/results.json` must come from an actual reproducible script run.

## Repository Layout
- `docs/ARCHITECTURE.md` — Full HLD, LLD, data contracts, and technical glossary.
- `PROGRESS.md` — Active milestone checklist (update after every completed step).
- `ml/data/ingest_and_filter.py` — Step 1 PhysioNet BIDMC ingestion + causal Butterworth DSP + SQI gate.
- `ml/models/` — Phase 2 lightweight 1D-TCN + Random Forest baseline + ONNX INT8 export.
- `web/` — Phase 3 Vite + React + TypeScript browser app (60fps waveform canvas, ONNX Runtime Web, live webcam rPPG, SBAR brief).

## How to Work With the User
- The user is on **macOS** using **VS Code** and wants to learn every deep-tech engineering concept as we build.
- Before running major commands or writing new modules, briefly explain *what* the code does and *why* the design choice matters in 2–3 sentences.
- After completing any task in `PROGRESS.md`, check it off and suggest the next single smallest step.

## Immediate Next Task (Step 1)
1. Create Python virtual environment `.venv` and install `requirements.txt`.
2. Run `python ml/data/ingest_and_filter.py --record bidmc01`.
3. Verify `ml/data/processed/bidmc01_dsp_diagnostic.png` and `bidmc01_processed.npz` are created.
4. Initialize Git and push Commit #1 to the user's `vagalis` GitHub repository.
