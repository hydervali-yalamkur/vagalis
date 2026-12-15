"""Classical Random Forest baseline on causal waveform features.

Extracts strictly causal per-window time-domain, frequency-domain, peak HRV,
and ECG-PPG pulse-transit features solely from filtered [3, 1500] (50 Hz)
waveforms, trains a subject-disjoint Random Forest classifier, calibrates on
val if needed, and logs test metrics + end-to-end single-window latency.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.signal import correlate, find_peaks
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.utils import (
    ARTIFACTS_DIR,
    assert_subject_disjoint,
    benchmark_latency_ms,
    compute_classification_metrics,
    file_size_kb,
    load_split,
)

FS_HZ = 50.0


def _channel_spectral_features(sig: np.ndarray, freqs: np.ndarray, bands: list[tuple[float, float]]) -> list[float]:
    """Compute Hann-windowed spectral power ratios, dominant freq, and entropy."""
    centered = sig - np.mean(sig)
    win = np.hanning(len(centered))
    psd = np.abs(np.fft.rfft(centered * win)) ** 2
    total_power = float(np.sum(psd)) + 1e-12

    feats: list[float] = [float(np.log1p(total_power))]
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs <= hi)
        band_power = float(np.sum(psd[mask])) if np.any(mask) else 0.0
        feats.append(band_power / total_power)

    # Dominant physiological frequency within union of configured bands
    lo_all = min(b[0] for b in bands)
    hi_all = max(b[1] for b in bands)
    valid_mask = (freqs >= lo_all) & (freqs <= hi_all)
    if np.any(valid_mask):
        sub_freqs = freqs[valid_mask]
        sub_psd = psd[valid_mask]
        dom_freq = float(sub_freqs[int(np.argmax(sub_psd))])
    else:
        dom_freq = 0.0
    feats.append(dom_freq)

    # Normalized spectral entropy
    p_norm = psd / total_power
    p_nz = p_norm[p_norm > 1e-12]
    entropy = -float(np.sum(p_nz * np.log2(p_nz))) / max(np.log2(len(psd)), 1.0)
    feats.append(entropy)
    return feats


def _peak_rate_hrv(sig: np.ndarray, min_dist_samples: int, prominence_scale: float = 0.5) -> tuple[float, float, float, float]:
    """Estimate rate (bpm), SDNN (ms), RMSSD (ms), and early-to-late rate delta."""
    std = float(np.std(sig))
    if std < 1e-6:
        return 0.0, 0.0, 0.0, 0.0
    peaks, _ = find_peaks(sig, distance=min_dist_samples, prominence=prominence_scale * std)
    if len(peaks) < 3:
        return 0.0, 0.0, 0.0, 0.0

    rr_sec = np.diff(peaks) / FS_HZ
    rr_ms = rr_sec * 1000.0
    mean_rr = float(np.mean(rr_sec))
    rate_bpm = 60.0 / mean_rr if mean_rr > 1e-6 else 0.0
    sdnn_ms = float(np.std(rr_ms))
    rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))) if len(rr_ms) >= 2 else 0.0

    # Within-window causal trajectory: late half vs early half peak rate
    mid = len(sig) // 2
    p_early = peaks[peaks < mid]
    p_late = peaks[peaks >= mid]
    if len(p_early) >= 2 and len(p_late) >= 2:
        r_early = 60.0 / max(float(np.mean(np.diff(p_early))) / FS_HZ, 1e-6)
        r_late = 60.0 / max(float(np.mean(np.diff(p_late))) / FS_HZ, 1e-6)
        delta_bpm = r_late - r_early
    else:
        delta_bpm = 0.0
    return float(rate_bpm), sdnn_ms, rmssd_ms, float(delta_bpm)


def _ecg_ppg_coupling(ecg: np.ndarray, ppg: np.ndarray) -> tuple[float, float]:
    """Estimate causal pulse-transit lag (ms) and peak normalized cross-correlation."""
    e_std = float(np.std(ecg))
    p_std = float(np.std(ppg))
    if e_std < 1e-6 or p_std < 1e-6:
        return 0.0, 0.0
    e_z = (ecg - np.mean(ecg)) / e_std
    p_z = (ppg - np.mean(ppg)) / p_std
    # Lag from 50 ms (2 samples) to 450 ms (22 samples)
    max_lag = int(0.45 * FS_HZ)
    min_lag = int(0.05 * FS_HZ)
    xcorr = correlate(p_z, e_z, mode="full") / len(e_z)
    center = len(e_z) - 1
    seg = xcorr[center + min_lag : center + max_lag + 1]
    if len(seg) == 0:
        return 0.0, 0.0
    best_idx = int(np.argmax(np.abs(seg)))
    lag_ms = ((min_lag + best_idx) / FS_HZ) * 1000.0
    return float(lag_ms), float(seg[best_idx])


def extract_window_features(window: np.ndarray) -> np.ndarray:
    """Extract causal feature vector from one [3, 1500] 50 Hz window."""
    feats: list[float] = []
    freqs = np.fft.rfftfreq(window.shape[1], d=1.0 / FS_HZ)
    band_specs = [
        [(0.5, 4.0), (4.0, 15.0)],       # ECG
        [(0.5, 3.5), (3.5, 8.0)],        # PPG
        [(0.1, 0.25), (0.25, 0.5)],      # RESP
    ]

    mid = window.shape[1] // 2
    for ch in range(3):
        s = window[ch]
        std = float(np.std(s))
        q25, q50, q75 = np.percentile(s, [25.0, 50.0, 75.0])
        p05, p95 = np.percentile(s, [5.0, 95.0])
        rms = float(np.sqrt(np.mean(s ** 2)))
        diff_rms = float(np.sqrt(np.mean(np.diff(s) ** 2)))
        zcr = float(np.mean(np.diff(np.signbit(s - q50))))

        # Within-window causal energy drift (second 15s vs first 15s)
        rms_early = float(np.sqrt(np.mean(s[:mid] ** 2))) + 1e-6
        rms_late = float(np.sqrt(np.mean(s[mid:] ** 2))) + 1e-6
        energy_ratio = rms_late / rms_early

        feats.extend([
            float(np.mean(s)),
            std,
            rms,
            float(q75 - q25),
            float(p95 - p05),
            diff_rms,
            zcr,
            energy_ratio,
        ])
        feats.extend(_channel_spectral_features(s, freqs, band_specs[ch]))

    # Peak HRV and cardiopulmonary rate proxies
    ecg_hr, ecg_sdnn, ecg_rmssd, ecg_dhr = _peak_rate_hrv(window[0], min_dist_samples=15, prominence_scale=0.6)
    ppg_pr, ppg_sdnn, ppg_rmssd, ppg_dpr = _peak_rate_hrv(window[1], min_dist_samples=15, prominence_scale=0.4)
    resp_rr, resp_sd, _, resp_drr = _peak_rate_hrv(window[2], min_dist_samples=75, prominence_scale=0.35)
    feats.extend([
        ecg_hr, ecg_sdnn, ecg_rmssd, ecg_dhr,
        ppg_pr, ppg_sdnn, ppg_rmssd, ppg_dpr,
        resp_rr, resp_sd, resp_drr,
        ecg_hr - ppg_pr,
    ])

    ptt_ms, xcorr_peak = _ecg_ppg_coupling(window[0], window[1])
    feats.extend([ptt_ms, xcorr_peak])
    return np.asarray(feats, dtype=np.float32)


def extract_features_batch(X: np.ndarray) -> np.ndarray:
    """Extract causal feature matrix [N, F] for a batch [N, 3, 1500]."""
    return np.vstack([extract_window_features(X[i]) for i in range(X.shape[0])])


def train_and_evaluate_rf(
    n_estimators: int = 300,
    max_depth: int = 12,
    seed: int = 42,
    save_artifact: bool = True,
) -> dict:
    """Train Random Forest baseline and return structured benchmark metrics."""
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    assert_subject_disjoint(train["patient_id"], val["patient_id"], test["patient_id"])

    print("[RF] Extracting causal waveform features for train/val/test...")
    X_tr = extract_features_batch(train["X"])
    X_va = extract_features_batch(val["X"])
    X_te = extract_features_batch(test["X"])
    y_tr, y_va, y_te = train["y"], val["y"], test["y"]

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)

    # Set single-thread for deterministic single-window edge latency comparison
    clf_edge = clf
    clf_edge.n_jobs = 1

    val_prob = clf_edge.predict_proba(X_va)[:, 1]
    test_prob = clf_edge.predict_proba(X_te)[:, 1]

    val_metrics = compute_classification_metrics(y_va, val_prob)
    test_metrics = compute_classification_metrics(y_te, test_prob)

    artifact_path = ARTIFACTS_DIR / "baseline_rf.pkl"
    if save_artifact:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(artifact_path, "wb") as f:
            pickle.dump({"model": clf_edge, "n_features": X_tr.shape[1]}, f)

    sample_win = test["X"][0]

    def _infer_single() -> np.ndarray:
        feat = extract_window_features(sample_win).reshape(1, -1)
        return clf_edge.predict_proba(feat)

    p50_ms, p95_ms = benchmark_latency_ms(_infer_single, warmup=20, runs=150)
    size_kb = file_size_kb(artifact_path) if artifact_path.exists() else 0.0

    print(
        f"[RF] Feature dim={X_tr.shape[1]} | Val AUROC={val_metrics['auroc']:.4f} "
        f"| Test AUROC={test_metrics['auroc']:.4f}, AUPRC={test_metrics['auprc']:.4f}, "
        f"Brier={test_metrics['brier_score']:.4f}, ECE={test_metrics['ece']:.4f} "
        f"| Size={size_kb:.1f} KB | p95={p95_ms:.3f} ms"
    )
    return {
        "name": "Random Forest (Feature Baseline)",
        "model_key": "random_forest_baseline",
        "precision": "FP64 (sklearn)",
        "artifact_path": str(artifact_path.relative_to(REPO_ROOT)),
        "size_kb": size_kb,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "val": val_metrics,
        "test": test_metrics,
        "n_features": int(X_tr.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Vagalis Random Forest baseline.")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate_rf(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        seed=args.seed,
        save_artifact=True,
    )


if __name__ == "__main__":
    main()
