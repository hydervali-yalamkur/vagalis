import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { HelpCircle, Pause, Play, Radio, RotateCcw, Stethoscope, Video } from "lucide-react";
import { DoctorBriefCard } from "./components/DoctorBriefCard";
import { EdgeChipPanel } from "./components/EdgeChipPanel";
import { HowItWorksDrawer } from "./components/HowItWorksDrawer";
import { type AnomalyBand, WaveformCanvas } from "./components/WaveformCanvas";
import { WebcamRppgPanel } from "./components/WebcamRppgPanel";
import { EdgeOnnxEngine } from "./engine/ortInferenceEngine";
import { HysteresisDriftMachine, SQI_GATE_THRESHOLD } from "./engine/hysteresisStateMachine";
import { synthesizeSbarBrief } from "./engine/sbarSynthesizer";
import { PosRppgExtractor } from "./rppg/posExtractor";
import type {
  DataMode,
  EdgeInferenceResult,
  ExecutionBackend,
  HysteresisSnapshot,
  ReplayManifest,
  ReplayRecording,
  RppgTelemetrySnapshot,
} from "./types";

const SPEED_OPTIONS = [1, 2, 5, 10] as const;

const DEFAULT_MANIFEST: ReplayManifest = {
  cohort_split: "test",
  model: {
    file: "/models/tcn_edge_int8.onnx",
    precision: "INT8",
    size_kb: 224.49,
  },
  replays: [
    {
      patient_id: "bidmc51",
      slug: "bidmc51_stable",
      file: "/replays/bidmc51_stable.json",
      profile: "stable",
      title: "BIDMC-51 · Stable Sinus Baseline",
      subtitle: "Normocardic sinus rhythm (HR ~90 bpm, SpO2 98-99%)",
      window_count: 91,
      duration_sec: 480,
      positive_windows: 0,
      payload_kb: 544.4,
    },
    {
      patient_id: "bidmc24",
      slug: "bidmc24_transition",
      file: "/replays/bidmc24_transition.json",
      profile: "transitioning",
      title: "BIDMC-24 · Autonomic Drift Transition",
      subtitle: "Escalating borderline tachypnea & HR drift crossing WATCH -> ESCALATE",
      window_count: 91,
      duration_sec: 480,
      positive_windows: 87,
      payload_kb: 541.7,
    },
    {
      patient_id: "bidmc40",
      slug: "bidmc40_high_risk",
      file: "/replays/bidmc40_high_risk.json",
      profile: "high_risk",
      title: "BIDMC-40 · Persistent Tachycardic Stress",
      subtitle: "Sustained elevated HR (~110 bpm) & autonomic stress load",
      window_count: 91,
      duration_sec: 480,
      positive_windows: 91,
      payload_kb: 537.5,
    },
  ],
};

export const App: React.FC = () => {
  const engineRef = useRef<EdgeOnnxEngine | null>(null);
  if (!engineRef.current) engineRef.current = new EdgeOnnxEngine();

  const hysteresisRef = useRef<HysteresisDriftMachine | null>(null);
  if (!hysteresisRef.current) hysteresisRef.current = new HysteresisDriftMachine();

  const rppgRef = useRef<PosRppgExtractor | null>(null);
  if (!rppgRef.current) rppgRef.current = new PosRppgExtractor();

  const [mode, setMode] = useState<DataMode>("replay");
  const [manifest, setManifest] = useState<ReplayManifest>(DEFAULT_MANIFEST);
  const manifestRef = useRef<ReplayManifest>(manifest);
  manifestRef.current = manifest;
  const [selectedSlug, setSelectedSlug] = useState<string>("bidmc24_transition");
  const [recording, setRecording] = useState<ReplayRecording | null>(null);
  const [loadingText, setLoadingText] = useState<string>("Loading test cohort recording…");
  const [engineError, setEngineError] = useState<string | null>(null);

  const [backend, setBackend] = useState<ExecutionBackend>("Initializing");
  const [modelSizeKb, setModelSizeKb] = useState<number>(224.49);

  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [speed, setSpeed] = useState<number>(2);
  const [helpOpen, setHelpOpen] = useState<boolean>(false);
  const [currentWindowIdx, setCurrentWindowIdx] = useState<number>(0);
  const [highlightedWindowId, setHighlightedWindowId] = useState<string | null>(null);

  const [history, setHistory] = useState<EdgeInferenceResult[]>([]);
  const [hysteresis, setHysteresis] = useState<HysteresisSnapshot>(() =>
    hysteresisRef.current!.snapshot()
  );
  const [anomalyBands, setAnomalyBands] = useState<AnomalyBand[]>([]);

  const [rppgSnapshot, setRppgSnapshot] = useState<RppgTelemetrySnapshot>({
    hrBpm: null,
    hrvRmssdMs: null,
    rrRpm: null,
    sqi: 0,
    fps: 0,
    lumaMean: 0,
    bufferFillPct: 0,
  });

  // High-frequency animation cursor (samples at 50 Hz) kept in ref for 60fps rendering.
  const sampleCursorRef = useRef<number>(1500);
  const lastEvaluatedIdxRef = useRef<number>(-1);
  const inferenceQueueBusyRef = useRef<boolean>(false);
  const predictionCacheRef = useRef<Map<string, EdgeInferenceResult[]>>(new Map());
  const baselineVitalsRef = useRef<{ hr: number | null; rr: number | null }>({
    hr: null,
    rr: null,
  });

  const getSampleCursor = useCallback(() => sampleCursorRef.current, []);

  // Initialize ONNX Runtime Web singleton + refresh replay manifest in parallel.
  useEffect(() => {
    let mounted = true;
    const engine = engineRef.current!;

    void engine
      .initialize("/models/tcn_edge_int8.onnx")
      .then(() => {
        if (!mounted) return;
        setBackend(engine.backend);
        if (engine.modelSizeKb > 0) setModelSizeKb(engine.modelSizeKb);
        setEngineError(null);
      })
      .catch((err) => {
        if (!mounted) return;
        setEngineError(err instanceof Error ? err.message : "Initialization failure");
        setBackend("Error");
      });

    const base = import.meta.env.BASE_URL ?? "/";
    const normalizedBase = base.endsWith("/") ? base : `${base}/`;
    void fetch(`${normalizedBase}replays/manifest.json`)
      .then(async (resp) => {
        if (!resp.ok) return;
        const mf = (await resp.json()) as ReplayManifest;
        if (mounted) setManifest(mf);
      })
      .catch(() => {
        // Keep DEFAULT_MANIFEST if manifest fetch fails transiently.
      });

    return () => {
      mounted = false;
    };
  }, []);

  // Slice [1, 3, 1500] Float32Array directly from stitched replay channels.
  const sliceReplayWindow = useCallback(
    (rec: ReplayRecording, windowIdx: number): Float32Array => {
      const win = rec.windows[windowIdx];
      const winSamples = rec.window_sec * rec.fs_hz;
      const startSample = win.timestamp_sec * rec.fs_hz;
      const out = new Float32Array(3 * winSamples);
      const { ecg, ppg, resp } = rec.channels;
      for (let i = 0; i < winSamples; i++) {
        const src = startSample + i;
        out[i] = ecg[src] ?? 0;
        out[winSamples + i] = ppg[src] ?? 0;
        out[2 * winSamples + i] = resp[src] ?? 0;
      }
      return out;
    },
    []
  );

  const evaluateReplayWindow = useCallback(
    async (rec: ReplayRecording, windowIdx: number): Promise<EdgeInferenceResult> => {
      const cache = predictionCacheRef.current.get(rec.patient_id);
      if (cache && cache[windowIdx]) {
        return cache[windowIdx];
      }

      const engine = engineRef.current!;
      const win = rec.windows[windowIdx];
      let res: EdgeInferenceResult;

      if (win.sqi < SQI_GATE_THRESHOLD) {
        res = {
          windowId: win.window_id,
          timestampSec: win.timestamp_sec,
          sqi: win.sqi,
          instabilityProb: 0,
          autonomicStressIndex: 0,
          attribution: { ecg: 0.33, ppg: 0.34, resp: 0.33 },
          latencyMs: 0,
          backend: engine.backend,
          suppressedBySqi: true,
          vitals: win.vitals,
          deltas: win.deltas,
          referenceLabel: win.reference_label,
        };
      } else {
        const tensor = sliceReplayWindow(rec, windowIdx);
        const raw = await engine.predict(tensor);
        res = {
          windowId: win.window_id,
          timestampSec: win.timestamp_sec,
          sqi: win.sqi,
          instabilityProb: raw.instabilityProb,
          autonomicStressIndex: raw.autonomicStressIndex,
          attribution: raw.attribution,
          latencyMs: raw.latencyMs,
          backend: raw.backend,
          suppressedBySqi: false,
          vitals: win.vitals,
          deltas: win.deltas,
          referenceLabel: win.reference_label,
        };
      }

      const existing = cache ?? [];
      existing[windowIdx] = res;
      predictionCacheRef.current.set(rec.patient_id, existing);
      return res;
    },
    [sliceReplayWindow]
  );

  // Rebuilds exact hysteresis trajectory sequentially from window 0..targetIdx.
  const syncReplayUpToIndex = useCallback(
    async (rec: ReplayRecording, targetIdx: number) => {
      if (inferenceQueueBusyRef.current) return;
      inferenceQueueBusyRef.current = true;
      try {
        const machine = hysteresisRef.current!;
        machine.reset();
        const results: EdgeInferenceResult[] = [];
        const bands: AnomalyBand[] = [];
        const strideSamples = rec.stride_sec * rec.fs_hz;
        const winSamples = rec.window_sec * rec.fs_hz;

        for (let idx = 0; idx <= targetIdx; idx++) {
          const r = await evaluateReplayWindow(rec, idx);
          const snap = machine.step({
            windowId: r.windowId,
            timestampSec: r.timestampSec,
            sqi: r.sqi,
            probability: r.instabilityProb,
          });
          results.push(r);
          const winEnd = r.timestampSec * rec.fs_hz + winSamples;
          bands.push({
            startSample: Math.max(0, winEnd - strideSamples),
            endSample: winEnd,
            state: snap.state,
            windowId: r.windowId,
          });
        }

        lastEvaluatedIdxRef.current = targetIdx;
        setCurrentWindowIdx(targetIdx);
        setHistory(results);
        setHysteresis(machine.snapshot());
        setAnomalyBands(bands);
      } finally {
        inferenceQueueBusyRef.current = false;
      }
    },
    [evaluateReplayWindow]
  );

  // Load selected patient replay JSON immediately so waveforms auto-start scrolling.
  useEffect(() => {
    if (mode !== "replay") return;
    let cancelled = false;

    async function loadPatient() {
      const curManifest = manifestRef.current;
      const entry =
        curManifest.replays.find((r) => r.slug === selectedSlug) ?? curManifest.replays[0];
      if (!entry) return;
      setLoadingText(`Loading ${entry.title}…`);
      try {
        const base = import.meta.env.BASE_URL ?? "/";
        const normalizedBase = base.endsWith("/") ? base : `${base}/`;
        const resp = await fetch(`${normalizedBase}${entry.file.replace(/^\//, "")}`);
        if (!resp.ok) throw new Error(`Failed to fetch ${entry.file}`);
        const rec = (await resp.json()) as ReplayRecording;
        if (cancelled) return;

        setRecording(rec);
        setHighlightedWindowId(null);
        sampleCursorRef.current = rec.window_sec * rec.fs_hz;
        lastEvaluatedIdxRef.current = -1;
        setCurrentWindowIdx(0);
        setHistory([]);
        setAnomalyBands([]);
        hysteresisRef.current!.reset();
        setHysteresis(hysteresisRef.current!.snapshot());
        setLoadingText("");
        setIsPlaying(true);

        if (engineRef.current!.ready) {
          await syncReplayUpToIndex(rec, 0);
        }
      } catch (err) {
        if (!cancelled) {
          setEngineError(err instanceof Error ? err.message : "Failed to load patient recording");
          setLoadingText("");
        }
      }
    }

    void loadPatient();
    return () => {
      cancelled = true;
    };
  }, [mode, selectedSlug, syncReplayUpToIndex]);

  // Trigger catch-up inference automatically as soon as ONNX finishes loading.
  useEffect(() => {
    if (mode !== "replay" || !recording || !engineRef.current!.ready) return;
    const winSamples = recording.window_sec * recording.fs_hz;
    const strideSamples = recording.stride_sec * recording.fs_hz;
    const completedIdx = Math.min(
      recording.windows.length - 1,
      Math.max(0, Math.floor((sampleCursorRef.current - winSamples) / strideSamples))
    );
    if (lastEvaluatedIdxRef.current < completedIdx) {
      void syncReplayUpToIndex(recording, completedIdx);
    }
  }, [backend, mode, recording, syncReplayUpToIndex]);

  // Continuous playback loop advancing 50 Hz cursor and evaluating every 5s stride.
  useEffect(() => {
    if (mode !== "replay" || !recording || !isPlaying) return;

    let rafId = 0;
    let lastNow = performance.now();
    const maxSamples = recording.channels.ecg.length;
    const winSamples = recording.window_sec * recording.fs_hz;
    const strideSamples = recording.stride_sec * recording.fs_hz;

    const tick = (now: number) => {
      const dtSec = Math.min(0.1, (now - lastNow) / 1000);
      lastNow = now;

      let nextCursor = sampleCursorRef.current + dtSec * recording.fs_hz * speed;
      if (nextCursor >= maxSamples) {
        nextCursor = maxSamples;
        setIsPlaying(false);
      }
      sampleCursorRef.current = nextCursor;

      const completedIdx = Math.min(
        recording.windows.length - 1,
        Math.max(0, Math.floor((nextCursor - winSamples) / strideSamples))
      );

      if (
        engineRef.current!.ready &&
        completedIdx > lastEvaluatedIdxRef.current &&
        !inferenceQueueBusyRef.current
      ) {
        // Step sequentially in case fast speed (10x) crossed multiple 5s strides.
        void (async () => {
          inferenceQueueBusyRef.current = true;
          try {
            const machine = hysteresisRef.current!;
            const nextResults: EdgeInferenceResult[] = [];
            const nextBands: AnomalyBand[] = [];
            for (let idx = lastEvaluatedIdxRef.current + 1; idx <= completedIdx; idx++) {
              const r = await evaluateReplayWindow(recording, idx);
              const snap = machine.step({
                windowId: r.windowId,
                timestampSec: r.timestampSec,
                sqi: r.sqi,
                probability: r.instabilityProb,
              });
              nextResults.push(r);
              const winEnd = r.timestampSec * recording.fs_hz + winSamples;
              nextBands.push({
                startSample: Math.max(0, winEnd - strideSamples),
                endSample: winEnd,
                state: snap.state,
                windowId: r.windowId,
              });
              lastEvaluatedIdxRef.current = idx;
            }
            if (nextResults.length > 0) {
              setCurrentWindowIdx(completedIdx);
              setHistory((prev) => [...prev, ...nextResults]);
              setHysteresis(machine.snapshot());
              setAnomalyBands((prev) => [...prev, ...nextBands]);
            }
          } finally {
            inferenceQueueBusyRef.current = false;
          }
        })();
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [backend, evaluateReplayWindow, isPlaying, mode, recording, speed]);

  const handleSeekWindow = useCallback(
    (windowId: string, timestampSec: number) => {
      if (mode !== "replay" || !recording) return;
      const idx = recording.windows.findIndex(
        (w) => w.window_id === windowId || w.timestamp_sec === timestampSec
      );
      if (idx < 0) return;

      if (!engineRef.current!.ready) return;
      const targetWin = recording.windows[idx];
      sampleCursorRef.current = (targetWin.timestamp_sec + recording.window_sec) * recording.fs_hz;
      setHighlightedWindowId(targetWin.window_id);
      setIsPlaying(false);
      void syncReplayUpToIndex(recording, idx);
    },
    [mode, recording, syncReplayUpToIndex]
  );

  const handleResetReplay = useCallback(() => {
    if (!recording) return;
    sampleCursorRef.current = recording.window_sec * recording.fs_hz;
    setHighlightedWindowId(null);
    setIsPlaying(true);
    void syncReplayUpToIndex(recording, 0);
  }, [recording, syncReplayUpToIndex]);

  const handleModeChange = useCallback((nextMode: DataMode) => {
    setMode(nextMode);
    setHistory([]);
    setAnomalyBands([]);
    setHighlightedWindowId(null);
    hysteresisRef.current!.reset();
    setHysteresis(hysteresisRef.current!.snapshot());
    baselineVitalsRef.current = { hr: null, rr: null };
    if (nextMode === "webcam") {
      rppgRef.current!.reset();
    }
  }, []);

  const handleWebcamWindowReady = useCallback(
    async (tensorData: Float32Array, snap: RppgTelemetrySnapshot) => {
      const engine = engineRef.current!;
      if (!engine.ready) return;

      if (baselineVitalsRef.current.hr === null && snap.hrBpm !== null) {
        baselineVitalsRef.current.hr = snap.hrBpm;
      }
      if (baselineVitalsRef.current.rr === null && snap.rrRpm !== null) {
        baselineVitalsRef.current.rr = snap.rrRpm;
      }

      const tSec = Math.round(rppgRef.current!.getTotalSamples50Hz() / 50);
      const windowId = `rppg_t${String(tSec).padStart(4, "0")}`;

      let res: EdgeInferenceResult;
      if (snap.sqi < SQI_GATE_THRESHOLD) {
        res = {
          windowId,
          timestampSec: tSec,
          sqi: snap.sqi,
          instabilityProb: 0,
          autonomicStressIndex: 0,
          attribution: { ecg: 0.33, ppg: 0.34, resp: 0.33 },
          latencyMs: 0,
          backend: engine.backend,
          suppressedBySqi: true,
          vitals: { hr_bpm: snap.hrBpm, rr_rpm: snap.rrRpm, spo2_pct: null },
          deltas: {
            d_hr:
              snap.hrBpm !== null && baselineVitalsRef.current.hr !== null
                ? Number((snap.hrBpm - baselineVitalsRef.current.hr).toFixed(1))
                : null,
            d_rr:
              snap.rrRpm !== null && baselineVitalsRef.current.rr !== null
                ? Number((snap.rrRpm - baselineVitalsRef.current.rr).toFixed(1))
                : null,
            d_spo2: null,
          },
        };
      } else {
        const pred = await engine.predict(tensorData);
        res = {
          windowId,
          timestampSec: tSec,
          sqi: snap.sqi,
          instabilityProb: pred.instabilityProb,
          autonomicStressIndex: pred.autonomicStressIndex,
          attribution: pred.attribution,
          latencyMs: pred.latencyMs,
          backend: pred.backend,
          suppressedBySqi: false,
          vitals: { hr_bpm: snap.hrBpm, rr_rpm: snap.rrRpm, spo2_pct: null },
          deltas: {
            d_hr:
              snap.hrBpm !== null && baselineVitalsRef.current.hr !== null
                ? Number((snap.hrBpm - baselineVitalsRef.current.hr).toFixed(1))
                : null,
            d_rr:
              snap.rrRpm !== null && baselineVitalsRef.current.rr !== null
                ? Number((snap.rrRpm - baselineVitalsRef.current.rr).toFixed(1))
                : null,
            d_spo2: null,
          },
        };
      }

      const nextSnap = hysteresisRef.current!.step({
        windowId: res.windowId,
        timestampSec: res.timestampSec,
        sqi: res.sqi,
        probability: res.instabilityProb,
      });

      setHistory((prev) => [...prev.slice(-89), res]);
      setHysteresis(nextSnap);
    },
    []
  );

  const getWebcamWaveforms = useCallback(
    (count: number) => rppgRef.current!.getRecentWaveforms(count),
    []
  );

  const latestResult = history.length > 0 ? history[history.length - 1] : null;
  const liveSqi =
    mode === "webcam" ? rppgSnapshot.sqi : latestResult ? latestResult.sqi : 1.0;

  const p95LatencyMs = useMemo(() => {
    const valid = history.filter((h) => !h.suppressedBySqi && h.latencyMs > 0).map((h) => h.latencyMs);
    if (valid.length === 0) return null;
    valid.sort((a, b) => a - b);
    const idx = Math.min(valid.length - 1, Math.floor(0.95 * (valid.length - 1)));
    return valid[idx];
  }, [history]);

  const subjectLabel =
    mode === "webcam"
      ? "Local Camera POS Subject"
      : recording
        ? recording.patient_id.toUpperCase()
        : selectedSlug.toUpperCase();

  const brief = useMemo(
    () =>
      synthesizeSbarBrief({
        subjectLabel,
        mode,
        history,
        hysteresis,
      }),
    [history, hysteresis, mode, subjectLabel]
  );

  const currentTs = recording?.windows[currentWindowIdx]?.timestamp_sec ?? 0;
  const maxWinIdx = Math.max(0, (recording?.windows.length ?? 1) - 1);

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-block">
          <div className="brand-icon">
            <Stethoscope size={20} />
          </div>
          <div>
            <div className="brand-title">
              VAGALIS <span className="brand-tag">EDGE DIGITAL TWIN</span>
            </div>
            <div className="brand-sub">
              Client-Side Cardiopulmonary &amp; Autonomic Drift Monitor · ONNX INT8 Inference
            </div>
          </div>
        </div>

        <div className="top-bar-actions">
          <div className="mode-switch" role="tablist" aria-label="Telemetry Source Mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "replay"}
              className={`mode-btn ${mode === "replay" ? "mode-active" : ""}`}
              onClick={() => handleModeChange("replay")}
            >
              <Radio size={15} />
              ICU Replay (Unseen Test Cohort)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "webcam"}
              className={`mode-btn ${mode === "webcam" ? "mode-active" : ""}`}
              onClick={() => handleModeChange("webcam")}
            >
              <Video size={15} />
              Live Webcam rPPG
            </button>
          </div>
          <button
            type="button"
            className="help-btn"
            onClick={() => setHelpOpen(true)}
            aria-label="Open How It Works guide"
          >
            <HelpCircle size={15} />
            ? How It Works
          </button>
        </div>
      </header>

      {engineError && (
        <div className="error-banner">
          <strong>Runtime Alert:</strong> {engineError}
        </div>
      )}

      {mode === "replay" && (
        <section className="replay-toolbar" aria-label="ICU Replay Patient & Playback Controls">
          <div className="patient-selector" role="group" aria-label="Unseen Test Cohort Patients">
            {manifest.replays.map((entry) => (
              <button
                key={entry.slug}
                type="button"
                className={`patient-pill ${selectedSlug === entry.slug ? "patient-pill-active" : ""}`}
                onClick={() => {
                  setSelectedSlug(entry.slug);
                  setIsPlaying(true);
                }}
              >
                <span className={`profile-dot profile-${entry.profile}`} />
                <span className="patient-pill-text">
                  <strong>{entry.patient_id}</strong>
                  <small>
                    {entry.profile === "stable"
                      ? "Stable"
                      : entry.profile === "transitioning"
                        ? "Transitioning"
                        : "High-Risk"}
                  </small>
                </span>
              </button>
            ))}
          </div>

          <div className="playback-controls">
            <button
              type="button"
              className="ctrl-btn"
              onClick={() => setIsPlaying((p) => !p)}
              disabled={!recording || Boolean(loadingText)}
            >
              {isPlaying ? <Pause size={15} /> : <Play size={15} />}
              {isPlaying ? "Pause" : "Resume"}
            </button>
            <button
              type="button"
              className="ctrl-btn"
              onClick={handleResetReplay}
              disabled={!recording}
              title="Restart recording from t=0s"
            >
              <RotateCcw size={15} />
              Reset
            </button>
            <div className="speed-group" aria-label="Playback speed">
              {SPEED_OPTIONS.map((sp) => (
                <button
                  key={sp}
                  type="button"
                  className={`speed-btn mono ${speed === sp ? "speed-active" : ""}`}
                  onClick={() => setSpeed(sp)}
                >
                  {sp}x
                </button>
              ))}
            </div>
          </div>

          <div className="scrubber-wrap">
            <div className="scrubber-labels mono">
              <span>{recording ? recording.title : loadingText}</span>
              <span>
                Window {currentWindowIdx + 1}/{recording?.windows.length ?? 91} · t={currentTs}s /{" "}
                {recording?.windows[maxWinIdx]?.timestamp_sec ?? 450}s
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={maxWinIdx}
              value={currentWindowIdx}
              disabled={!recording}
              onChange={(e) => {
                if (!recording) return;
                const idx = Number(e.target.value);
                const w = recording.windows[idx];
                if (w) handleSeekWindow(w.window_id, w.timestamp_sec);
              }}
              className="timeline-slider"
              aria-label="Replay Window Timeline Scrubber"
            />
          </div>
        </section>
      )}

      <main className="dashboard-grid">
        <div className="col-primary">
          <WaveformCanvas
            mode={mode}
            fsHz={50}
            displaySeconds={12}
            replayChannels={recording?.channels ?? null}
            getSampleCursor={getSampleCursor}
            getWebcamWaveforms={getWebcamWaveforms}
            anomalyBands={anomalyBands}
            highlightedWindowId={highlightedWindowId}
            latestResult={latestResult}
          />

          <EdgeChipPanel
            backend={backend}
            modelSizeKb={modelSizeKb}
            latestResult={latestResult}
            p95LatencyMs={p95LatencyMs}
            windowCountEvaluated={history.length}
            liveSqi={liveSqi}
          />
        </div>

        <div className="col-secondary">
          {mode === "webcam" && (
            <WebcamRppgPanel
              extractor={rppgRef.current!}
              active={mode === "webcam"}
              snapshot={rppgSnapshot}
              onSnapshotUpdate={setRppgSnapshot}
              onFullWindowReady={handleWebcamWindowReady}
            />
          )}

          <DoctorBriefCard
            hysteresis={hysteresis}
            latestResult={latestResult}
            brief={brief}
            highlightedWindowId={highlightedWindowId}
            onSelectWindowId={handleSeekWindow}
          />
        </div>
      </main>

      <footer className="app-footer">
        Vagalis Edge-AI Research Prototype · Open-source BIDMC benchmark · Not FDA-cleared for clinical diagnosis.
      </footer>

      <HowItWorksDrawer open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  );
};
export default App;
