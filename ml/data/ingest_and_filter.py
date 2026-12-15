"""
Vagalis — Step 1: PhysioNet BIDMC Data Ingestion & Causal DSP Pipeline
------------------------------------------------------------------------
Downloads a real ICU physiological recording (ECG, PPG/PLETH, Respiration at 125 Hz)
from PhysioNet's public BIDMC dataset (no login or API key required), applies
hardware-realistic CAUSAL Butterworth bandpass filters (matching how a real wearable
chip processes streaming data), computes a Signal Quality Index (SQI) per 30-second
window, and saves a Raw vs. Cleaned diagnostic plot + processed .npz file.

Usage:
    python ml/data/ingest_and_filter.py --record bidmc01
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import matplotlib.pyplot as plt
import wfdb


# ---------------------------------------------------------------------------
# 1. Causal DSP Filtering (Second-Order Sections)
# ---------------------------------------------------------------------------
def causal_bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    order: int = 4,
) -> np.ndarray:
    """
    Applies a CAUSAL Butterworth bandpass filter using Second-Order Sections (SOS).

    Why causal (`sosfilt`) instead of zero-phase (`filtfilt`)?
    `filtfilt` runs forward and backward across the entire recording, meaning it
    peeks into future samples. A real wearable chip (Whoop, Apple Watch, MCU)
    cannot see the future—it filters sample-by-sample in real time. Using `sosfilt`
    ensures our offline Python pipeline matches real-time edge hardware behavior.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    sos = butter(order, [low, high], btype="bandpass", output="sos")

    # Initialize filter state with the first sample to prevent startup ringing spikes
    zi = sosfilt_zi(sos) * signal[0]
    filtered, _ = sosfilt(sos, signal, zi=zi)
    return filtered


def clean_nans(signal: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Replaces NaN sensor dropouts via linear interpolation and returns the
    fraction of valid (non-NaN) samples for Signal Quality Index (SQI) scoring.
    """
    valid_mask = ~np.isnan(signal)
    valid_ratio = float(np.mean(valid_mask))
    if valid_ratio == 1.0:
        return signal.copy(), 1.0
    if valid_ratio == 0.0:
        return np.zeros_like(signal), 0.0

    idx = np.arange(len(signal))
    cleaned = np.interp(idx, idx[valid_mask], signal[valid_mask])
    return cleaned, valid_ratio


# ---------------------------------------------------------------------------
# 2. Signal Quality Index (SQI) Gate
# ---------------------------------------------------------------------------
def compute_window_sqi(window: np.ndarray, valid_ratio: float) -> float:
    """
    Computes a lightweight Signal Quality Index (0.0 to 1.0) for a 30-second window.
    Flags two real-world wearable failure modes:
      1. Flatline / sensor detach (near-zero standard deviation)
      2. Severe motion artifact spikes (excessive kurtosis / extreme outliers)
    """
    if valid_ratio < 0.90:
        return 0.0

    std = float(np.std(window))
    if std < 1e-4:
        return 0.0  # Flatline / detached sensor

    # Measure fraction of extreme outlier samples (> 5 std from mean)
    z_scores = np.abs((window - np.mean(window)) / std)
    spike_fraction = float(np.mean(z_scores > 5.0))

    # Penalize excessive motion spikes smoothly
    sqi = valid_ratio * max(0.0, 1.0 - 10.0 * spike_fraction)
    return round(float(np.clip(sqi, 0.0, 1.0)), 3)


# ---------------------------------------------------------------------------
# 3. Channel Auto-Detection for PhysioNet BIDMC
# ---------------------------------------------------------------------------
def select_channels(sig_names: list[str]) -> dict[str, int]:
    """
    Maps standardized modality keys ('ecg', 'ppg', 'resp') to column indices
    in a PhysioNet BIDMC record.
    """
    upper_names = [name.strip(" ,\t\n").upper() for name in sig_names]
    mapping: dict[str, int] = {}

    # ECG: prefer Lead II, fallback to V, AVR, or any ECG label
    for candidate in ("II", "V", "AVR", "ECG", "MLII"):
        if candidate in upper_names:
            mapping["ecg"] = upper_names.index(candidate)
            break

    # PPG: labeled PLETH in BIDMC
    for candidate in ("PLETH", "PPG"):
        if candidate in upper_names:
            mapping["ppg"] = upper_names.index(candidate)
            break

    # Respiration: impedance pneumography labeled RESP
    for candidate in ("RESP", "RESPIRATION"):
        if candidate in upper_names:
            mapping["resp"] = upper_names.index(candidate)
            break

    missing = {"ecg", "ppg", "resp"} - set(mapping.keys())
    if missing:
        raise ValueError(
            f"Record missing expected modalities {missing}. "
            f"Available channels: {sig_names}"
        )
    return mapping


# ---------------------------------------------------------------------------
# 4. Main Ingestion, Filtering, Windowing & Diagnostic Plot
# ---------------------------------------------------------------------------
def run_pipeline(record_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Streaming '{record_name}' from PhysioNet (bidmc/1.0.0)...")
    record = wfdb.rdrecord(record_name, pn_dir="bidmc")
    fs = float(record.fs)
    duration_sec = record.p_signal.shape[0] / fs

    print(
        f"      Loaded {record.p_signal.shape[0]:,} samples @ {fs:.1f} Hz "
        f"({duration_sec:.1f}s) | Channels: {record.sig_name}"
    )

    ch_map = select_channels(record.sig_name)
    print(
        f"      Selected -> ECG: {record.sig_name[ch_map['ecg']]}, "
        f"PPG: {record.sig_name[ch_map['ppg']]}, "
        f"RESP: {record.sig_name[ch_map['resp']]}"
    )

    # Extract & clean NaNs
    raw_ecg, ecg_valid = clean_nans(record.p_signal[:, ch_map["ecg"]])
    raw_ppg, ppg_valid = clean_nans(record.p_signal[:, ch_map["ppg"]])
    raw_resp, resp_valid = clean_nans(record.p_signal[:, ch_map["resp"]])

    # Apply causal physiological bandpass filters
    print("[2/4] Applying causal 4th-order Butterworth bandpass filters...")
    filt_ecg = causal_bandpass_filter(raw_ecg, fs=fs, lowcut=0.5, highcut=40.0)
    filt_ppg = causal_bandpass_filter(raw_ppg, fs=fs, lowcut=0.5, highcut=8.0)
    filt_resp = causal_bandpass_filter(raw_resp, fs=fs, lowcut=0.1, highcut=0.5)

    # Slice into 30s sliding windows (5s stride) & score SQI
    win_samples = int(30 * fs)
    stride_samples = int(5 * fs)
    sqi_scores = []
    windows = []

    for start in range(0, len(filt_ecg) - win_samples + 1, stride_samples):
        end = start + win_samples
        sqi_ecg = compute_window_sqi(filt_ecg[start:end], ecg_valid)
        sqi_ppg = compute_window_sqi(filt_ppg[start:end], ppg_valid)
        sqi_resp = compute_window_sqi(filt_resp[start:end], resp_valid)
        joint_sqi = round(min(sqi_ecg, sqi_ppg, sqi_resp), 3)

        sqi_scores.append(joint_sqi)
        windows.append(
            np.stack([filt_ecg[start:end], filt_ppg[start:end], filt_resp[start:end]])
        )

    windows_arr = np.asarray(windows, dtype=np.float32)  # [N, 3, 3750]
    sqi_arr = np.asarray(sqi_scores, dtype=np.float32)
    passed = int(np.sum(sqi_arr >= 0.70))

    print(
        f"[3/4] Windowing complete -> {len(windows_arr)} windows (30s, 5s stride) | "
        f"SQI >= 0.70: {passed}/{len(windows_arr)} | Mean SQI: {np.mean(sqi_arr):.3f}"
    )

    # Save processed tensor locally so downstream training needs zero re-downloads
    npz_path = out_dir / f"{record_name}_processed.npz"
    np.savez_compressed(
        npz_path,
        windows=windows_arr,
        sqi=sqi_arr,
        fs=fs,
        record_name=record_name,
    )
    print(f"      Saved processed tensors -> {npz_path}")

    # Plot a 15-second snapshot (t=30s to t=45s) comparing Raw vs. Causal Filtered
    print("[4/4] Generating Raw vs. Causal-Filtered diagnostic plot...")
    s0, s1 = int(30 * fs), int(45 * fs)
    t = np.arange(s0, s1) / fs

    fig, axes = plt.subplots(3, 2, figsize=(13, 7), sharex=True)
    fig.suptitle(
        f"Vagalis Step 1 — {record_name} (15s Snapshot @ {fs:.0f} Hz) | "
        f"Mean SQI: {np.mean(sqi_arr):.2f}",
        fontsize=13,
        fontweight="bold",
    )

    rows = [
        ("ECG (0.5–40 Hz)", raw_ecg[s0:s1], filt_ecg[s0:s1], "#1f77b4"),
        ("PPG / PLETH (0.5–8 Hz)", raw_ppg[s0:s1], filt_ppg[s0:s1], "#d62728"),
        ("Respiration (0.1–0.5 Hz)", raw_resp[s0:s1], filt_resp[s0:s1], "#2ca02c"),
    ]

    for row_idx, (label, raw_sig, clean_sig, color) in enumerate(rows):
        axes[row_idx, 0].plot(t, raw_sig, color="#7f7f7f", linewidth=0.9)
        axes[row_idx, 0].set_ylabel(label, fontsize=9, fontweight="bold")
        if row_idx == 0:
            axes[row_idx, 0].set_title("Raw Sensor Stream")

        axes[row_idx, 1].plot(t, clean_sig, color=color, linewidth=1.1)
        if row_idx == 0:
            axes[row_idx, 1].set_title("Causal Butterworth Filtered (Edge-Ready)")

        for col_idx in (0, 1):
            axes[row_idx, col_idx].grid(True, alpha=0.25)

    axes[2, 0].set_xlabel("Time (seconds)")
    axes[2, 1].set_xlabel("Time (seconds)")
    plt.tight_layout()

    plot_path = out_dir / f"{record_name}_dsp_diagnostic.png"
    plt.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"      Saved diagnostic plot -> {plot_path}")
    print("Done! Open the PNG to inspect your first cleaned human physiology stream.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vagalis Step 1 Ingestion & Causal DSP")
    parser.add_argument("--record", type=str, default="bidmc01", help="BIDMC record ID (bidmc01..bidmc53)")
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/processed"), help="Output directory")
    args = parser.parse_args()
    run_pipeline(args.record, args.out_dir)