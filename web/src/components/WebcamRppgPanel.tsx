import React, { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Video } from "lucide-react";
import { PosRppgExtractor } from "../rppg/posExtractor";
import type { RppgTelemetrySnapshot } from "../types";

interface WebcamRppgPanelProps {
  extractor: PosRppgExtractor;
  active: boolean;
  snapshot: RppgTelemetrySnapshot;
  onSnapshotUpdate: (snap: RppgTelemetrySnapshot) => void;
  onFullWindowReady: (tensorData: Float32Array, snap: RppgTelemetrySnapshot) => void;
}

export const WebcamRppgPanel: React.FC<WebcamRppgPanelProps> = ({
  extractor,
  active,
  snapshot,
  onSnapshotUpdate,
  onFullWindowReady,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const workCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [cameraRunning, setCameraRunning] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  useEffect(() => {
    if (!active) {
      setCameraRunning(false);
      return;
    }

    let stream: MediaStream | null = null;
    let rafId = 0;
    let cancelled = false;
    let lastSnapshotMs = 0;
    let lastInferenceMs = 0;

    async function startCamera() {
      try {
        setCameraError(null);
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Browser mediaDevices camera API unavailable in this context.");
        }
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: { ideal: 480 },
            height: { ideal: 360 },
            frameRate: { ideal: 30 },
          },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        await video.play();
        extractor.reset();
        setCameraRunning(true);

        const workCanvas = workCanvasRef.current ?? document.createElement("canvas");
        workCanvasRef.current = workCanvas;

        const loop = (nowMs: number) => {
          if (cancelled) return;
          if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
            const w = 160;
            const h = Math.max(90, Math.round((video.videoHeight / video.videoWidth) * w));
            if (workCanvas.width !== w || workCanvas.height !== h) {
              workCanvas.width = w;
              workCanvas.height = h;
            }
            const wCtx = workCanvas.getContext("2d", { willReadFrequently: true });
            if (wCtx) {
              wCtx.drawImage(video, 0, 0, w, h);
              const roi = extractor.ingestVideoFrame(wCtx, w, h, nowMs);

              const ov = overlayCanvasRef.current;
              if (ov) {
                const oCtx = ov.getContext("2d");
                if (oCtx) {
                  ov.width = w;
                  ov.height = h;
                  oCtx.clearRect(0, 0, w, h);
                  oCtx.strokeStyle = "#22d3ee";
                  oCtx.lineWidth = 1.5;
                  oCtx.setLineDash([4, 3]);
                  oCtx.strokeRect(roi.roiX, roi.roiY, roi.roiW, roi.roiH);
                }
              }

              if (nowMs - lastSnapshotMs >= 600) {
                lastSnapshotMs = nowMs;
                const snap = extractor.computeSnapshot();
                onSnapshotUpdate(snap);

                if (extractor.hasFullWindow() && nowMs - lastInferenceMs >= 5000) {
                  const tensor = extractor.getInferenceTensorData();
                  if (tensor) {
                    lastInferenceMs = nowMs;
                    onFullWindowReady(tensor, snap);
                  }
                }
              }
            }
          }
          rafId = requestAnimationFrame(loop);
        };

        rafId = requestAnimationFrame(loop);
      } catch (err) {
        setCameraRunning(false);
        setCameraError(err instanceof Error ? err.message : "Unable to start webcam rPPG");
      }
    }

    startCamera();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
      setCameraRunning(false);
    };
  }, [active, extractor, onFullWindowReady, onSnapshotUpdate]);

  return (
    <div className="panel rppg-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <Video size={16} className="icon-emerald" />
          <h2>Optical POS rPPG Extraction</h2>
        </div>
        <span className={`meta-pill mono ${cameraRunning ? "pill-live" : ""}`}>
          {cameraRunning ? `LIVE ${snapshot.fps.toFixed(0)} FPS` : "STANDBY"}
        </span>
      </div>

      <div className="rppg-body">
        <div className="camera-box">
          <video ref={videoRef} muted playsInline className="camera-video" />
          <canvas ref={overlayCanvasRef} className="camera-overlay" />
          {!cameraRunning && (
            <div className="camera-fallback">
              {cameraError ? (
                <>
                  <CameraOff size={22} className="icon-amber" />
                  <p>{cameraError}</p>
                </>
              ) : (
                <>
                  <Camera size={22} className="icon-cyan" />
                  <p>Initializing camera ROI for Plane-Orthogonal-to-Skin rPPG…</p>
                </>
              )}
            </div>
          )}
        </div>

        <div className="rppg-stats">
          <div className="rppg-stat-row">
            <span>Pulse Rate (HR)</span>
            <strong className="mono">{snapshot.hrBpm !== null ? `${snapshot.hrBpm} bpm` : "Acquiring…"}</strong>
          </div>
          <div className="rppg-stat-row">
            <span>HRV (RMSSD)</span>
            <strong className="mono">
              {snapshot.hrvRmssdMs !== null ? `${snapshot.hrvRmssdMs} ms` : "Acquiring…"}
            </strong>
          </div>
          <div className="rppg-stat-row">
            <span>Resp Estimate</span>
            <strong className="mono">{snapshot.rrRpm !== null ? `${snapshot.rrRpm} /min` : "Acquiring…"}</strong>
          </div>
          <div className="rppg-stat-row">
            <span>ROI Luma / SQI</span>
            <strong className="mono">
              {snapshot.lumaMean} · {snapshot.sqi.toFixed(2)}
            </strong>
          </div>
          <div className="rppg-warmup">
            <div className="gauge-header">
              <span>30s TCN Window Buffer</span>
              <span className="mono">{snapshot.bufferFillPct}%</span>
            </div>
            <div className="gauge-track">
              <div className="gauge-fill fill-emerald" style={{ width: `${snapshot.bufferFillPct}%` }} />
            </div>
          </div>
          <p className="rppg-note">
            ROI RGB pixels compute orthogonal chrominance planes S₁ = Gₙ−Bₙ and S₂ = Gₙ+Bₙ−2Rₙ locally; raw video frames never leave browser RAM.
          </p>
        </div>
      </div>
    </div>
  );
};
