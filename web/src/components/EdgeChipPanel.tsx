import React from "react";
import { Activity, Cpu, Info, Lock, ShieldCheck, Waves } from "lucide-react";
import type { EdgeInferenceResult, ExecutionBackend } from "../types";

interface EdgeChipPanelProps {
  backend: ExecutionBackend;
  modelSizeKb: number;
  latestResult: EdgeInferenceResult | null;
  p95LatencyMs: number | null;
  windowCountEvaluated: number;
  liveSqi: number;
}

export const EdgeChipPanel: React.FC<EdgeChipPanelProps> = ({
  backend,
  modelSizeKb,
  latestResult,
  p95LatencyMs,
  windowCountEvaluated,
  liveSqi,
}) => {
  const sqiPass = liveSqi >= 0.7;
  const latencyValue = latestResult ? latestResult.latencyMs : null;
  const sloLatencyPass = (p95LatencyMs ?? latencyValue ?? 0) < 10;

  return (
    <div className="panel edge-chip-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <Cpu className="icon-cyan" size={16} />
          <h2>Edge Compute &amp; Privacy Telemetry</h2>
        </div>
        <span className={`backend-badge ${backend === "WebGPU" ? "backend-gpu" : "backend-wasm"}`}>
          {backend}
        </span>
      </div>

      <div className="edge-metrics-grid">
        <div className="edge-metric-tile">
          <span className="tile-label tooltip-trigger" tabIndex={0}>
            Inference Latency <Info size={11} className="hint-icon" />
            <span className="tooltip-bubble" role="tooltip">
              On-device forward pass time for our 224.5 KB INT8 temporal neural network inside browser WebAssembly SIMD.
            </span>
          </span>
          <div className="tile-value-row">
            <span className="tile-value mono">
              {latencyValue !== null ? `${latencyValue.toFixed(2)}` : "—"}
            </span>
            <span className="tile-unit">ms</span>
          </div>
          <span className="tile-sub mono">
            {p95LatencyMs !== null ? `p95: ${p95LatencyMs.toFixed(2)} ms` : "Awaiting window"} ·{" "}
            <strong className={sloLatencyPass ? "text-emerald" : "text-amber"}>
              SLO &lt; 10ms
            </strong>
          </span>
        </div>

        <div className="edge-metric-tile">
          <span className="tile-label">Quantized Model</span>
          <div className="tile-value-row">
            <span className="tile-value mono">{modelSizeKb > 0 ? modelSizeKb.toFixed(1) : "224.5"}</span>
            <span className="tile-unit">KB</span>
          </div>
          <span className="tile-sub mono">TCNEdge INT8 · 40.4K params</span>
        </div>

        <div className="edge-metric-tile">
          <span className="tile-label tooltip-trigger" tabIndex={0}>
            SQI Gate <Info size={11} className="hint-icon" />
            <span className="tooltip-bubble" role="tooltip">
              Signal Quality Index (0.00–1.00). Windows below 0.70 pause risk escalation so loose leads or motion artifacts never cause false alarms.
            </span>
          </span>
          <div className="tile-value-row">
            <span className={`tile-value mono ${sqiPass ? "text-emerald" : "text-amber"}`}>
              {liveSqi.toFixed(2)}
            </span>
            <span className="tile-unit">{sqiPass ? "PASS" : "HOLD"}</span>
          </div>
          <div className="sqi-bar-track">
            <div
              className={`sqi-bar-fill ${sqiPass ? "fill-emerald" : "fill-amber"}`}
              style={{ width: `${Math.min(100, Math.round(liveSqi * 100))}%` }}
            />
          </div>
        </div>

        <div className="edge-metric-tile">
          <span className="tile-label">Windows Evaluated</span>
          <div className="tile-value-row">
            <span className="tile-value mono">{windowCountEvaluated}</span>
            <span className="tile-unit">win</span>
          </div>
          <span className="tile-sub mono">30s causal · 5s stride</span>
        </div>
      </div>

      <div className="privacy-banner">
        <div className="privacy-banner-left">
          <ShieldCheck className="icon-emerald" size={18} />
          <div>
            <div className="privacy-title">0 Bytes Raw Biometrics Egress</div>
            <div className="privacy-sub">
              Raw 50 Hz waveforms &amp; camera frames remain 100% isolated in browser RAM.
            </div>
          </div>
        </div>
        <div className="privacy-pill mono">
          <Lock size={12} /> LOCAL ONNX
        </div>
      </div>

      {latestResult && (
        <div className="vitals-strip">
          <div className="vital-chip">
            <Activity size={13} className="icon-emerald" />
            <span className="vital-name">HR</span>
            <span className="vital-val mono">
              {latestResult.vitals.hr_bpm !== null ? `${Math.round(latestResult.vitals.hr_bpm)} bpm` : "—"}
            </span>
          </div>
          <div className="vital-chip">
            <Waves size={13} className="icon-violet" />
            <span className="vital-name">RR</span>
            <span className="vital-val mono">
              {latestResult.vitals.rr_rpm !== null ? `${Math.round(latestResult.vitals.rr_rpm)} /m` : "—"}
            </span>
          </div>
          <div className="vital-chip">
            <span className="vital-name">SpO₂</span>
            <span className="vital-val mono">
              {latestResult.vitals.spo2_pct !== null ? `${Math.round(latestResult.vitals.spo2_pct)}%` : "rPPG"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
