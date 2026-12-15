import React, { useEffect, useRef } from "react";
import type { DataMode, DriftState, EdgeInferenceResult } from "../types";

export interface AnomalyBand {
  startSample: number;
  endSample: number;
  state: DriftState;
  windowId: string;
}

interface WaveformCanvasProps {
  mode: DataMode;
  fsHz: number;
  displaySeconds?: number;
  /** Replay mode: full continuous arrays + fractional sample cursor */
  replayChannels?: {
    ecg: number[];
    ppg: number[];
    resp: number[];
  } | null;
  getSampleCursor: () => number;
  /** Webcam mode: pull most recent N samples directly on animation frame */
  getWebcamWaveforms?: (count: number) => {
    ecg: Float32Array;
    ppg: Float32Array;
    resp: Float32Array;
  };
  anomalyBands: AnomalyBand[];
  highlightedWindowId: string | null;
  latestResult: EdgeInferenceResult | null;
}

interface LeadSpec {
  key: "ecg" | "ppg" | "resp";
  label: string;
  sublabel: string;
  color: string;
  glow: string;
}

const LEADS: LeadSpec[] = [
  {
    key: "ecg",
    label: "LEAD II ECG",
    sublabel: "0.5–20 Hz Causal SOS",
    color: "#22d3ee",
    glow: "rgba(34, 211, 238, 0.35)",
  },
  {
    key: "ppg",
    label: "PLETH PPG",
    sublabel: "0.5–8 Hz Pulse Wave",
    color: "#34d399",
    glow: "rgba(52, 211, 153, 0.32)",
  },
  {
    key: "resp",
    label: "RESPIRATION",
    sublabel: "0.1–0.5 Hz Effort",
    color: "#a78bfa",
    glow: "rgba(167, 139, 250, 0.32)",
  },
];

function autoScaleBounds(values: Float32Array): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isFinite(v)) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || max - min < 1e-4) {
    return { min: -1, max: 1 };
  }
  const pad = (max - min) * 0.14;
  return { min: min - pad, max: max + pad };
}

export const WaveformCanvas: React.FC<WaveformCanvasProps> = ({
  mode,
  fsHz,
  displaySeconds = 12,
  replayChannels,
  getSampleCursor,
  getWebcamWaveforms,
  anomalyBands,
  highlightedWindowId,
  latestResult,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const propsRef = useRef({
    mode,
    fsHz,
    displaySeconds,
    replayChannels,
    getSampleCursor,
    getWebcamWaveforms,
    anomalyBands,
    highlightedWindowId,
    latestResult,
  });

  propsRef.current = {
    mode,
    fsHz,
    displaySeconds,
    replayChannels,
    getSampleCursor,
    getWebcamWaveforms,
    anomalyBands,
    highlightedWindowId,
    latestResult,
  };

  useEffect(() => {
    let rafId = 0;

    const renderFrame = () => {
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cssW = canvas.clientWidth;
        const cssH = canvas.clientHeight;
        if (cssW > 0 && cssH > 0) {
          const targetW = Math.floor(cssW * dpr);
          const targetH = Math.floor(cssH * dpr);
          if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
          }

          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.save();
            ctx.scale(dpr, dpr);

            const {
              mode: curMode,
              fsHz: curFs,
              displaySeconds: curSec,
              replayChannels: curReplay,
              getSampleCursor: cursorFn,
              getWebcamWaveforms: webcamFn,
              anomalyBands: bands,
              highlightedWindowId: activeHighlightId,
            } = propsRef.current;

            const nVisible = Math.max(100, Math.floor(curSec * curFs));

            // Background slate
            ctx.fillStyle = "#060b14";
            ctx.fillRect(0, 0, cssW, cssH);

            // Subtle clinical timing grid (1s major vertical lines, 0.2s minor)
            const pxPerSec = cssW / curSec;
            ctx.lineWidth = 1;
            for (let s = 0; s <= curSec * 5; s++) {
              const x = (s / 5) * pxPerSec;
              const isMajor = s % 5 === 0;
              ctx.strokeStyle = isMajor ? "rgba(148, 163, 184, 0.13)" : "rgba(148, 163, 184, 0.045)";
              ctx.beginPath();
              ctx.moveTo(x, 0);
              ctx.lineTo(x, cssH);
              ctx.stroke();
            }

            const headSample = curMode === "replay" ? cursorFn() : nVisible;
            const viewStartSample = headSample - nVisible;

            // Draw anomaly highlight bands visible inside the current viewport
            if (curMode === "replay") {
              for (const band of bands) {
                if (band.endSample < viewStartSample || band.startSample > headSample) continue;
                const x1 = Math.max(0, ((band.startSample - viewStartSample) / nVisible) * cssW);
                const x2 = Math.min(cssW, ((band.endSample - viewStartSample) / nVisible) * cssW);
                const isSelected = activeHighlightId !== null && band.windowId === activeHighlightId;

                if (band.state === "ESCALATE") {
                  ctx.fillStyle = isSelected
                    ? "rgba(239, 68, 68, 0.24)"
                    : "rgba(239, 68, 68, 0.11)";
                } else if (band.state === "WATCH") {
                  ctx.fillStyle = isSelected
                    ? "rgba(245, 158, 11, 0.24)"
                    : "rgba(245, 158, 11, 0.11)";
                } else if (band.state === "DEGRADED_SQI") {
                  ctx.fillStyle = "rgba(100, 116, 139, 0.16)";
                } else if (isSelected) {
                  ctx.fillStyle = "rgba(34, 211, 238, 0.16)";
                } else {
                  continue;
                }

                ctx.fillRect(x1, 0, Math.max(2, x2 - x1), cssH);
                if (isSelected) {
                  ctx.strokeStyle = "rgba(248, 250, 252, 0.65)";
                  ctx.lineWidth = 1.5;
                  ctx.strokeRect(x1, 2, Math.max(2, x2 - x1), cssH - 4);
                }
              }
            }

            // Prepare slice buffers for all 3 tracks
            const trackData: Record<"ecg" | "ppg" | "resp", Float32Array> = {
              ecg: new Float32Array(nVisible),
              ppg: new Float32Array(nVisible),
              resp: new Float32Array(nVisible),
            };

            if (curMode === "replay" && curReplay) {
              const total = curReplay.ecg.length;
              const startIdx = Math.floor(headSample - nVisible);
              for (let i = 0; i < nVisible; i++) {
                const idx = startIdx + i;
                if (idx >= 0 && idx < total) {
                  trackData.ecg[i] = curReplay.ecg[idx];
                  trackData.ppg[i] = curReplay.ppg[idx];
                  trackData.resp[i] = curReplay.resp[idx];
                }
              }
            } else if (curMode === "webcam" && webcamFn) {
              const recent = webcamFn(nVisible);
              const offset = Math.max(0, nVisible - recent.ecg.length);
              trackData.ecg.set(recent.ecg, offset);
              trackData.ppg.set(recent.ppg, offset);
              trackData.resp.set(recent.resp, offset);
            }

            const trackHeight = cssH / LEADS.length;

            LEADS.forEach((lead, trackIdx) => {
              const yTop = trackIdx * trackHeight;
              const yMid = yTop + trackHeight * 0.54;
              const padY = trackHeight * 0.16;

              if (trackIdx > 0) {
                ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(0, yTop);
                ctx.lineTo(cssW, yTop);
                ctx.stroke();
              }

              // Zero-reference hairline
              ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
              ctx.beginPath();
              ctx.moveTo(0, yMid);
              ctx.lineTo(cssW, yMid);
              ctx.stroke();

              const buf = trackData[lead.key];
              const { min, max } = autoScaleBounds(buf);
              const span = max - min;

              ctx.save();
              ctx.strokeStyle = lead.color;
              ctx.shadowColor = lead.glow;
              ctx.shadowBlur = 7;
              ctx.lineWidth = 1.65;
              ctx.lineJoin = "round";
              ctx.beginPath();

              for (let i = 0; i < nVisible; i++) {
                const x = (i / (nVisible - 1)) * cssW;
                const norm = (buf[i] - min) / span; // 0..1
                const y = yTop + trackHeight - padY - norm * (trackHeight - padY * 2);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              }
              ctx.stroke();
              ctx.restore();

              // Lead HUD tag
              const labelText =
                curMode === "webcam" && lead.key === "ecg"
                  ? "PULSE DERIVATIVE (POS)"
                  : curMode === "webcam" && lead.key === "ppg"
                    ? "WEBCAM rPPG (POS)"
                    : curMode === "webcam" && lead.key === "resp"
                      ? "RESP ENVELOPE (rPPG)"
                      : lead.label;

              ctx.font = "600 11px 'JetBrains Mono', monospace";
              ctx.fillStyle = lead.color;
              ctx.fillText(labelText, 12, yTop + 18);

              ctx.font = "400 10px 'Inter', sans-serif";
              ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
              ctx.fillText(lead.sublabel, 12, yTop + 32);
            });

            ctx.restore();
          }
        }
      }
      rafId = requestAnimationFrame(renderFrame);
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <div className="panel waveform-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <span className="live-dot" />
          <h2>Multi-Lead Telemetry Monitor</h2>
          <span className="meta-pill">50 Hz Causal · {displaySeconds}s Sweep · 60 FPS Canvas</span>
        </div>
        <div className="legend-row">
          <span className="legend-chip legend-watch">WATCH ≥ 55%</span>
          <span className="legend-chip legend-escalate">ESCALATE ≥ 70%</span>
          {latestResult && (
            <span className="meta-pill mono">{latestResult.windowId}</span>
          )}
        </div>
      </div>

      <div className="canvas-frame">
        <canvas ref={canvasRef} className="waveform-canvas" />
      </div>
    </div>
  );
};
