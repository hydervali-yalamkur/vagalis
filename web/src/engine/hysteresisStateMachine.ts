/**
 * Hysteresis Drift State Machine (ADR-004).
 *
 * Suppresses transient false alarms using consecutive window streaks and a
 * symmetric recovery deadband:
 *   - SQI < 0.70  -> DEGRADED_SQI (holds underlying risk state with decay)
 *   - >= 2 consecutive windows with p >= 0.55 -> WATCH
 *   - >= 3 consecutive windows with p >= 0.70 -> ESCALATE
 *   - >= 2 consecutive windows with p < 0.45  -> step down / recover to NORMAL
 */

import type { DriftState, HysteresisSnapshot, StateTransitionEvent } from "../types";

export const SQI_GATE_THRESHOLD = 0.7;
export const WATCH_PROB_THRESHOLD = 0.55;
export const ESCALATE_PROB_THRESHOLD = 0.7;
export const RECOVERY_PROB_THRESHOLD = 0.45;
export const WATCH_CONSECUTIVE_REQUIRED = 2;
export const ESCALATE_CONSECUTIVE_REQUIRED = 3;
export const RECOVERY_CONSECUTIVE_REQUIRED = 2;

export class HysteresisDriftMachine {
  private displayState: DriftState = "NORMAL";
  private activeRiskState: Exclude<DriftState, "DEGRADED_SQI"> = "NORMAL";
  private watchStreak = 0;
  private escalateStreak = 0;
  private recoveryStreak = 0;
  private transitionLog: StateTransitionEvent[] = [];

  reset(): HysteresisSnapshot {
    this.displayState = "NORMAL";
    this.activeRiskState = "NORMAL";
    this.watchStreak = 0;
    this.escalateStreak = 0;
    this.recoveryStreak = 0;
    this.transitionLog = [];
    return this.snapshot();
  }

  snapshot(): HysteresisSnapshot {
    return {
      state: this.displayState,
      activeRiskState: this.activeRiskState,
      watchStreak: this.watchStreak,
      escalateStreak: this.escalateStreak,
      recoveryStreak: this.recoveryStreak,
      transitionLog: [...this.transitionLog],
    };
  }

  step(params: {
    windowId: string;
    timestampSec: number;
    sqi: number;
    probability: number;
  }): HysteresisSnapshot {
    const { windowId, timestampSec, sqi, probability } = params;
    const prevDisplay = this.displayState;

    if (sqi < SQI_GATE_THRESHOLD) {
      // Hold prior escalation memory while decaying upward streaks gently so a
      // brief motion artifact never clears or fabricates an alert.
      this.watchStreak = Math.max(0, this.watchStreak - 1);
      this.escalateStreak = Math.max(0, this.escalateStreak - 1);
      this.displayState = "DEGRADED_SQI";

      if (prevDisplay !== "DEGRADED_SQI") {
        this.transitionLog.unshift({
          windowId,
          timestampSec,
          from: prevDisplay,
          to: "DEGRADED_SQI",
          probability,
          sqi,
          reason: `SQI ${sqi.toFixed(2)} below ${SQI_GATE_THRESHOLD.toFixed(2)} gate; inference suppressed`,
        });
      }
      return this.snapshot();
    }

    // Update streak counters cleanly.
    if (probability >= WATCH_PROB_THRESHOLD) {
      this.watchStreak += 1;
      this.recoveryStreak = 0;
    } else if (probability < RECOVERY_PROB_THRESHOLD) {
      this.watchStreak = 0;
      this.recoveryStreak += 1;
    } else {
      // Deadband [0.45, 0.55): neither escalates nor resets stability memory fast.
      this.recoveryStreak = 0;
    }

    if (probability >= ESCALATE_PROB_THRESHOLD) {
      this.escalateStreak += 1;
    } else {
      this.escalateStreak = 0;
    }

    let nextRisk = this.activeRiskState;
    let reason = "";

    if (
      this.activeRiskState !== "ESCALATE" &&
      this.escalateStreak >= ESCALATE_CONSECUTIVE_REQUIRED
    ) {
      nextRisk = "ESCALATE";
      reason = `${this.escalateStreak} consecutive windows >= ${ESCALATE_PROB_THRESHOLD.toFixed(2)}`;
    } else if (
      this.activeRiskState === "NORMAL" &&
      this.watchStreak >= WATCH_CONSECUTIVE_REQUIRED
    ) {
      nextRisk = "WATCH";
      reason = `${this.watchStreak} consecutive windows >= ${WATCH_PROB_THRESHOLD.toFixed(2)}`;
    } else if (
      this.activeRiskState !== "NORMAL" &&
      this.recoveryStreak >= RECOVERY_CONSECUTIVE_REQUIRED
    ) {
      nextRisk = this.activeRiskState === "ESCALATE" ? "WATCH" : "NORMAL";
      this.recoveryStreak = 0;
      reason = `Recovered below ${RECOVERY_PROB_THRESHOLD.toFixed(2)} across ${RECOVERY_CONSECUTIVE_REQUIRED} windows`;
    }

    this.activeRiskState = nextRisk;
    this.displayState = nextRisk;

    if (this.displayState !== prevDisplay) {
      this.transitionLog.unshift({
        windowId,
        timestampSec,
        from: prevDisplay,
        to: this.displayState,
        probability,
        sqi,
        reason: reason || `SQI recovered (${sqi.toFixed(2)})`,
      });
    }

    return this.snapshot();
  }
}
