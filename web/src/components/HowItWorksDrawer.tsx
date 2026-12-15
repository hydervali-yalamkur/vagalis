import React, { useEffect } from "react";
import { BookOpen, CheckSquare, ShieldCheck, X } from "lucide-react";

interface HowItWorksDrawerProps {
  open: boolean;
  onClose: () => void;
}

const DECODER_ITEMS = [
  {
    term: "SQI (Signal Quality Index)",
    summary:
      "A real-time waveform health score (0.00–1.00) that mutes risk escalation whenever sensor motion, flatlines, or poor lighting corrupt the signal.",
  },
  {
    term: "Hysteresis",
    summary:
      "Two-way confirmation memory that waits for consecutive elevated windows before alarming and sustained recovery before clearing, eliminating alarm chatter.",
  },
  {
    term: "INT8 Edge AI",
    summary:
      "A causal 1D temporal neural network compressed to 8-bit integer weights (224.5 KB) so it runs in ~1 ms directly inside your browser via WebAssembly.",
  },
  {
    term: "rPPG (Remote Photoplethysmography)",
    summary:
      "Contactless optical pulse sensing that detects subtle skin-color shifts under ambient light to recover pulse wave, heart rate, and HRV from your webcam.",
  },
  {
    term: "SBAR Clinical Brief",
    summary:
      "Situation, Background, Assessment, and Recommendation handoff format turning noisy trends into a 15-second summary anchored to clickable evidence windows.",
  },
  {
    term: "0 Bytes Egress",
    summary:
      "Architectural privacy guarantee ensuring raw 50 Hz physiological traces and webcam frames remain 100% isolated inside browser memory.",
  },
];

export const HowItWorksDrawer: React.FC<HowItWorksDrawerProps> = ({ open, onClose }) => {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, open]);

  if (!open) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose} role="presentation">
      <aside
        className="drawer-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="how-it-works-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="drawer-header">
          <div className="panel-title-group">
            <BookOpen size={17} className="icon-cyan" />
            <h2 id="how-it-works-title">How Vagalis Works</h2>
          </div>
          <button type="button" className="drawer-close-btn" onClick={onClose} aria-label="Close guide">
            <X size={16} />
          </button>
        </div>

        <p className="drawer-intro">
          Vagalis runs continuous physiological signal processing and quantized temporal deep learning
          directly in your browser — with zero server inference and zero raw waveform uploads.
        </p>

        <section className="drawer-section">
          <div className="drawer-section-title">
            <CheckSquare size={15} className="icon-emerald" />
            <h3>Try This in 30 Seconds</h3>
          </div>
          <ol className="quickstart-list">
            <li>
              <strong>Watch Early Drift Escalation:</strong> Select{" "}
              <span className="mono inline-tag">bidmc24 (Transitioning)</span> in the top bar and switch
              speed to <span className="mono inline-tag">10x</span> to see the state machine climb from{" "}
              <span className="inline-emerald">NORMAL</span> → <span className="inline-amber">WATCH</span>{" "}
              (t=335s) → <span className="inline-red">ESCALATE</span> (t=340s).
            </li>
            <li>
              <strong>Inspect Clickable Evidence:</strong> Click any{" "}
              <span className="mono inline-tag">window_id</span> pill under the{" "}
              <strong>15s SBAR Brief</strong> to jump straight to that moment and highlight its anomaly
              band on the ICU monitor trace.
            </li>
            <li>
              <strong>Test Live Webcam rPPG:</strong> Switch the top toggle to{" "}
              <span className="mono inline-tag">Live Webcam rPPG</span> to extract your live pulse wave,
              heart rate, and HRV directly from camera light reflection on-device.
            </li>
          </ol>
        </section>

        <section className="drawer-section">
          <div className="drawer-section-title">
            <ShieldCheck size={15} className="icon-cyan" />
            <h3>Plain-English Decoder</h3>
          </div>
          <dl className="decoder-list">
            {DECODER_ITEMS.map((item) => (
              <div key={item.term} className="decoder-card">
                <dt>{item.term}</dt>
                <dd>{item.summary}</dd>
              </div>
            ))}
          </dl>
        </section>
      </aside>
    </div>
  );
};
