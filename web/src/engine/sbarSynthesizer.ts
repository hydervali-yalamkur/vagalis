/**
 * Deterministic On-Device 15-Second SBAR Clinical Brief Synthesizer.
 *
 * Operates strictly on compact, de-identified telemetry metrics and window_id
 * evidence anchors. Zero raw waveform samples cross into clinical summarization,
 * and zero external API keys are required for full verification.
 */

import type {
  ChannelAttribution,
  ChannelKey,
  DataMode,
  DriftState,
  EdgeInferenceResult,
  HysteresisSnapshot,
  SbarBrief,
  SbarCitation,
} from "../types";

const CHANNEL_LABELS: Record<ChannelKey, string> = {
  ecg: "ECG (chronotropic / R-R variability)",
  ppg: "PPG (peripheral pulse morphology)",
  resp: "RESP (ventilatory drive)",
};

function getDominantChannel(attr: ChannelAttribution): ChannelKey {
  if (attr.ecg >= attr.ppg && attr.ecg >= attr.resp) return "ecg";
  if (attr.ppg >= attr.ecg && attr.ppg >= attr.resp) return "ppg";
  return "resp";
}

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function synthesizeSbarBrief(params: {
  subjectLabel: string;
  mode: DataMode;
  history: EdgeInferenceResult[];
  hysteresis: HysteresisSnapshot;
}): SbarBrief | null {
  const { subjectLabel, mode, history, hysteresis } = params;
  if (history.length === 0) return null;

  const latest = history[history.length - 1];
  const validHistory = history.filter((h) => !h.suppressedBySqi);
  const dominantChannel = getDominantChannel(latest.attribution);

  // Build up to 3 high-value verifiable window_id citations:
  // 1) Earliest transition anchor (if any) or earliest baseline window
  // 2) Peak instability window
  // 3) Latest window
  const chosen = new Map<string, EdgeInferenceResult>();

  const firstTransition = hysteresis.transitionLog[hysteresis.transitionLog.length - 1];
  if (firstTransition) {
    const match = history.find((h) => h.windowId === firstTransition.windowId);
    if (match) chosen.set(match.windowId, match);
  }

  let peakWindow = validHistory[0] ?? latest;
  for (const item of validHistory) {
    if (item.instabilityProb > peakWindow.instabilityProb) {
      peakWindow = item;
    }
  }
  chosen.set(peakWindow.windowId, peakWindow);
  chosen.set(latest.windowId, latest);

  const citations: SbarCitation[] = Array.from(chosen.values())
    .sort((a, b) => a.timestampSec - b.timestampSec)
    .map((item) => {
      const transition = hysteresis.transitionLog.find((t) => t.windowId === item.windowId);
      const stateAtWindow: DriftState = transition
        ? transition.to
        : item.suppressedBySqi
          ? "DEGRADED_SQI"
          : item.instabilityProb >= 0.7
            ? "ESCALATE"
            : item.instabilityProb >= 0.55
              ? "WATCH"
              : "NORMAL";
      const hrStr = item.vitals.hr_bpm !== null ? `HR ${Math.round(item.vitals.hr_bpm)}` : "HR n/a";
      const rrStr = item.vitals.rr_rpm !== null ? `RR ${Math.round(item.vitals.rr_rpm)}` : "RR n/a";
      return {
        windowId: item.windowId,
        timestampSec: item.timestampSec,
        probability: item.instabilityProb,
        state: stateAtWindow,
        summary: `t=${formatClock(item.timestampSec)} · p=${(item.instabilityProb * 100).toFixed(1)}% · ${hrStr}, ${rrStr}`,
      };
    });

  // Compute exact compact JSON byte size of the de-identified summary contract.
  const compactContext = {
    subject: subjectLabel,
    state: hysteresis.state,
    window_ids: citations.map((c) => c.windowId),
    latest_prob: Number(latest.instabilityProb.toFixed(4)),
    stress_index: Number(latest.autonomicStressIndex.toFixed(1)),
    attribution: {
      ecg: Number(latest.attribution.ecg.toFixed(3)),
      ppg: Number(latest.attribution.ppg.toFixed(3)),
      resp: Number(latest.attribution.resp.toFixed(3)),
    },
    vitals: latest.vitals,
    deltas: latest.deltas,
  };
  const deidentifiedContextBytes = new TextEncoder().encode(JSON.stringify(compactContext)).length;

  const probPct = (latest.instabilityProb * 100).toFixed(1);
  const stressStr = latest.autonomicStressIndex.toFixed(1);
  const hrVal = latest.vitals.hr_bpm !== null ? `${Math.round(latest.vitals.hr_bpm)} bpm` : "unavailable";
  const rrVal = latest.vitals.rr_rpm !== null ? `${Math.round(latest.vitals.rr_rpm)} /min` : "unavailable";
  const spo2Val = latest.vitals.spo2_pct !== null ? `${latest.vitals.spo2_pct.toFixed(0)}%` : "unavailable";

  const deltaParts: string[] = [];
  if (latest.deltas.d_hr !== null) {
    deltaParts.push(`ΔHR ${latest.deltas.d_hr >= 0 ? "+" : ""}${latest.deltas.d_hr.toFixed(1)} bpm`);
  }
  if (latest.deltas.d_rr !== null) {
    deltaParts.push(`ΔRR ${latest.deltas.d_rr >= 0 ? "+" : ""}${latest.deltas.d_rr.toFixed(1)} /min`);
  }
  if (latest.deltas.d_spo2 !== null) {
    deltaParts.push(`ΔSpO2 ${latest.deltas.d_spo2 >= 0 ? "+" : ""}${latest.deltas.d_spo2.toFixed(1)}%`);
  }
  const deltaPhrase = deltaParts.length > 0 ? deltaParts.join(", ") : "baseline deltas pending";

  let headline = "Physiologic Homeostasis Preserved";
  let situation = `${subjectLabel} remains in NORMAL hysteresis state at t=${formatClock(latest.timestampSec)} (instability p=${probPct}%, stress index ${stressStr}/100).`;
  let recommendation = `Continue routine edge monitoring every 5s; no clinical escalation threshold breached.`;

  if (hysteresis.state === "DEGRADED_SQI") {
    headline = "Signal Quality Gate Active — Artifact Suppression";
    situation = `Telemetry window ${latest.windowId} failed Signal Quality Gate (SQI ${latest.sqi.toFixed(2)} < 0.70); prior risk memory (${hysteresis.activeRiskState}) preserved without triggering false alarms.`;
    recommendation =
      mode === "webcam"
        ? "Stabilize ambient lighting and keep forehead ROI centered for >= 5 seconds before re-evaluating drift."
        : "Inspect electrode/pulse-ox sensor contact and confirm signal amplitude recovers above SQI 0.70.";
  } else if (hysteresis.state === "ESCALATE") {
    headline = "Persistent Autonomic & Cardiopulmonary Drift";
    situation = `ESCALATE state triggered for ${subjectLabel} after >= 3 high-confidence windows (>= 70%): current instability p=${probPct}% and autonomic stress index ${stressStr}/100.`;
    recommendation = `Perform bedside cardiorespiratory assessment focusing on ${CHANNEL_LABELS[dominantChannel]}; click window citations below to inspect waveform onset.`;
  } else if (hysteresis.state === "WATCH") {
    headline = "Early Autonomic Drift Watch";
    situation = `WATCH state active for ${subjectLabel} at t=${formatClock(latest.timestampSec)} (p=${probPct}%, ${hysteresis.watchStreak} consecutive elevated windows above 55%).`;
    recommendation = `Increase bedside observation cadence and track ${CHANNEL_LABELS[dominantChannel]} over the next 2-3 windows for either recovery (<45%) or ESCALATE confirmation (>=70%).`;
  }

  const modalityNote =
    mode === "webcam"
      ? `Optical POS rPPG stream capturing live pulse wave & respiratory envelope; current HR ${hrVal}, RR ${rrVal}.`
      : `Causal 50 Hz 3-lead cohort replay (${subjectLabel}); current bedside numerics HR ${hrVal}, RR ${rrVal}, SpO2 ${spo2Val}.`;

  const background = `${modalityNote} Relative shift from initial patient baseline: ${deltaPhrase}.`;

  const attrPct = {
    ecg: Math.round(latest.attribution.ecg * 100),
    ppg: Math.round(latest.attribution.ppg * 100),
    resp: Math.round(latest.attribution.resp * 100),
  };

  const assessment = `TCNEdge INT8 attributes current trajectory to PPG ${attrPct.ppg}%, ECG ${attrPct.ecg}%, RESP ${attrPct.resp}% (dominant driver: ${dominantChannel.toUpperCase()}) with SQI ${latest.sqi.toFixed(2)} and peak observed p=${(peakWindow.instabilityProb * 100).toFixed(1)}% at ${peakWindow.windowId}.`;

  return {
    anchorWindowId: latest.windowId,
    anchorTimestampSec: latest.timestampSec,
    severity: hysteresis.state,
    headline,
    situation,
    background,
    assessment,
    recommendation,
    dominantChannel,
    citations,
    deidentifiedContextBytes,
  };
}
