import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileText,
  Info,
  PauseCircle,
  Sparkles,
} from "lucide-react";
import type { DriftState, EdgeInferenceResult, HysteresisSnapshot, SbarBrief } from "../types";

interface DoctorBriefCardProps {
  hysteresis: HysteresisSnapshot;
  latestResult: EdgeInferenceResult | null;
  brief: SbarBrief | null;
  highlightedWindowId: string | null;
  onSelectWindowId: (windowId: string, timestampSec: number) => void;
}

const STATE_STYLES: Record<DriftState, { badge: string; label: string }> = {
  NORMAL: { badge: "state-normal", label: "NORMAL" },
  WATCH: { badge: "state-watch", label: "WATCH" },
  ESCALATE: { badge: "state-escalate", label: "ESCALATE" },
  DEGRADED_SQI: { badge: "state-degraded", label: "DEGRADED SQI" },
};

function renderStateIcon(state: DriftState) {
  if (state === "ESCALATE") return <AlertTriangle size={15} />;
  if (state === "WATCH") return <Clock size={15} />;
  if (state === "DEGRADED_SQI") return <PauseCircle size={15} />;
  return <CheckCircle2 size={15} />;
}

export const DoctorBriefCard: React.FC<DoctorBriefCardProps> = ({
  hysteresis,
  latestResult,
  brief,
  highlightedWindowId,
  onSelectWindowId,
}) => {
  const style = STATE_STYLES[hysteresis.state];
  const probPct = latestResult ? Math.round(latestResult.instabilityProb * 100) : 0;
  const stressVal = latestResult ? latestResult.autonomicStressIndex : 0;
  const attr = latestResult?.attribution ?? { ecg: 0.33, ppg: 0.34, resp: 0.33 };

  return (
    <div className="panel doctor-brief-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <FileText className="icon-cyan" size={16} />
          <h2>Drift State Machine &amp; 15s SBAR Brief</h2>
        </div>
        <span className={`state-badge ${style.badge}`}>
          {renderStateIcon(hysteresis.state)}
          {style.label}
        </span>
      </div>

      {/* Risk + Stress Gauges & Hysteresis Streaks */}
      <div className="risk-summary-row">
        <div className="gauge-block">
          <div className="gauge-header">
            <span>Instability Probability</span>
            <span className="mono gauge-num">{probPct}%</span>
          </div>
          <div className="gauge-track">
            <div
              className={`gauge-fill ${
                probPct >= 70 ? "fill-red" : probPct >= 55 ? "fill-amber" : "fill-cyan"
              }`}
              style={{ width: `${probPct}%` }}
            />
            <span className="threshold-marker" style={{ left: "55%" }} title="WATCH 55%" />
            <span className="threshold-marker threshold-high" style={{ left: "70%" }} title="ESCALATE 70%" />
          </div>
        </div>

        <div className="gauge-block">
          <div className="gauge-header">
            <span>Autonomic Stress Index</span>
            <span className="mono gauge-num">{stressVal.toFixed(1)} / 100</span>
          </div>
          <div className="gauge-track">
            <div className="gauge-fill fill-violet" style={{ width: `${Math.min(100, stressVal)}%` }} />
          </div>
        </div>
      </div>

      <div className="hysteresis-streaks mono tooltip-trigger tooltip-wide" tabIndex={0}>
        <span>WATCH streak: {hysteresis.watchStreak}/2 (≥55%)</span>
        <span>ESCALATE streak: {hysteresis.escalateStreak}/3 (≥70%)</span>
        <span>Recovery streak: {hysteresis.recoveryStreak}/2 (&lt;45%)</span>
        <Info size={12} className="hint-icon" />
        <span className="tooltip-bubble" role="tooltip">
          Anti-chatter confirmation memory: requires consecutive elevated windows to escalate (2 for WATCH, 3 for ESCALATE) and 2 calm windows below 45% to recover.
        </span>
      </div>

      {/* 3-Channel Modality Attribution */}
      <div className="attribution-section">
        <div className="section-caption">
          <span>3-Channel Model Attribution</span>
          <span className="mono">Dominant: {brief ? brief.dominantChannel.toUpperCase() : "—"}</span>
        </div>
        <div className="attribution-bars">
          {(
            [
              { key: "ecg", label: "ECG", val: attr.ecg, cls: "bar-ecg" },
              { key: "ppg", label: "PPG", val: attr.ppg, cls: "bar-ppg" },
              { key: "resp", label: "RESP", val: attr.resp, cls: "bar-resp" },
            ] as const
          ).map((item) => (
            <div key={item.key} className="attr-row">
              <span className="attr-label mono">{item.label}</span>
              <div className="attr-track">
                <div className={`attr-fill ${item.cls}`} style={{ width: `${Math.round(item.val * 100)}%` }} />
              </div>
              <span className="attr-pct mono">{Math.round(item.val * 100)}%</span>
            </div>
          ))}
        </div>
      </div>

      {/* Deterministic 15s SBAR Brief */}
      {brief ? (
        <div className="sbar-card">
          <div className="sbar-card-top">
            <div className="sbar-headline">
              <Sparkles size={14} className="icon-cyan" />
              <span>{brief.headline}</span>
            </div>
            <span className="meta-pill mono" title="Size of de-identified JSON summary contract">
              SBAR Context: {brief.deidentifiedContextBytes} B · On-Device
            </span>
          </div>

          <dl className="sbar-grid">
            <div className="sbar-row">
              <dt>S</dt>
              <dd>{brief.situation}</dd>
            </div>
            <div className="sbar-row">
              <dt>B</dt>
              <dd>{brief.background}</dd>
            </div>
            <div className="sbar-row">
              <dt>A</dt>
              <dd>{brief.assessment}</dd>
            </div>
            <div className="sbar-row">
              <dt>R</dt>
              <dd>{brief.recommendation}</dd>
            </div>
          </dl>

          <div className="citations-section">
            <span className="citations-label">Verifiable Evidence Windows (click to seek waveform):</span>
            <div className="citation-pills">
              {brief.citations.map((cit) => {
                const active = highlightedWindowId === cit.windowId;
                return (
                  <button
                    key={cit.windowId}
                    type="button"
                    className={`citation-btn mono ${active ? "citation-active" : ""}`}
                    onClick={() => onSelectWindowId(cit.windowId, cit.timestampSec)}
                    title={cit.summary}
                  >
                    <span className={`dot-mini dot-${cit.state.toLowerCase()}`} />
                    {cit.windowId} ({Math.round(cit.probability * 100)}%)
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        <div className="sbar-empty">
          Evaluating initial 30-second window to synthesize clinical brief…
        </div>
      )}

      {/* Compact Transition Log */}
      <div className="transition-log">
        <div className="section-caption">
          <span>Hysteresis State Transitions</span>
          <span className="mono">{hysteresis.transitionLog.length} event(s)</span>
        </div>
        {hysteresis.transitionLog.length === 0 ? (
          <div className="transition-empty">No state transitions yet in current session.</div>
        ) : (
          <ul className="transition-list">
            {hysteresis.transitionLog.slice(0, 4).map((ev, idx) => (
              <li key={`${ev.windowId}-${idx}`} className="transition-item">
                <button
                  type="button"
                  className="transition-link mono"
                  onClick={() => onSelectWindowId(ev.windowId, ev.timestampSec)}
                >
                  {ev.windowId}
                </button>
                <span className="transition-flow mono">
                  {ev.from} → <strong>{ev.to}</strong>
                </span>
                <span className="transition-reason">{ev.reason}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
};
