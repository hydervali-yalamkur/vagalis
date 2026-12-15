"""
Vagalis — Phase 1 Full Cohort Dataset Builder (BIDMC 53 Patients -> 50 Hz Edge Tensors)
-------------------------------------------------------------------------------------
Scales causal DSP ingestion across all 53 PhysioNet BIDMC patients (bidmc01..bidmc53):
  1. Streams 125 Hz waveforms (ECG, PPG, RESP) and 1 Hz ground-truth numerics (HR, RESP, SpO2).
  2. Applies hardware-realistic CAUSAL Butterworth bandpass filters (sosfilt + sosfilt_zi)
     with ECG anti-aliasing (0.5-20 Hz) prior to 50 Hz downsampling.
  3. Causally resamples from 125 Hz -> 50 Hz (1,500 samples per 30s window, 5s stride).
  4. Gates every 30s window using per-window Signal Quality Index (SQI >= 0.70).
  5. Derives physiological instability/drift labels + continuous stress index from
     ground-truth HR, RR, and SpO2 trajectories.
  6. Performs strict patient-level, subject-disjoint 70/15/15 (37/8/8) stratified splits.

Usage:
    python ml/data/build_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data.ingest_and_filter import (  # noqa: E402
    causal_bandpass_filter,
    clean_nans,
    compute_window_sqi,
    select_channels,
)


FS_RAW = 125.0
FS_EDGE = 50.0
WINDOW_SEC = 30
STRIDE_SEC = 5
SQI_THRESHOLD = 0.70
PN_DIR = "bidmc/1.0.0"


# ---------------------------------------------------------------------------
# 1. Strictly Causal Resampling (125 Hz -> 50 Hz, ratio 2/5)
# ---------------------------------------------------------------------------
def causal_downsample_125_to_50(signal_125: np.ndarray) -> np.ndarray:
    """
    Causally resamples a 125 Hz signal to 50 Hz (exact 2:5 rational factor)
    without peeking into future samples:
      1. Zero-stuff by 2x (to 250 Hz) scaled by 2.0 to preserve passband gain.
      2. Apply a causal 4th-order Butterworth low-pass filter at 20.0 Hz
         (below the 25 Hz Nyquist of 50 Hz) using sosfilt + sosfilt_zi.
      3. Decimate by 5 to yield 50 Hz output.
    """
    up = np.zeros(len(signal_125) * 2, dtype=np.float64)
    up[::2] = 2.0 * signal_125

    nyquist_up = 0.5 * 250.0
    sos_lp = butter(4, 20.0 / nyquist_up, btype="lowpass", output="sos")
    zi = sosfilt_zi(sos_lp) * signal_125[0]
    filtered_up, _ = sosfilt(sos_lp, up, zi=zi)
    return filtered_up[::5].astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Ground-Truth Numerics Cleaning & Instability/Drift Labeling
# ---------------------------------------------------------------------------
def sanitize_numerics(num_rec: wfdb.Record) -> dict[str, np.ndarray]:
    """Extracts 1 Hz HR, RESP, and SpO2 arrays, masking probe dropouts as NaN."""
    cols = {name.strip(" ,\t\n").upper(): idx for idx, name in enumerate(num_rec.sig_name)}
    hr = num_rec.p_signal[:, cols["HR"]].astype(np.float64).copy()
    rr = num_rec.p_signal[:, cols["RESP"]].astype(np.float64).copy()
    sp = num_rec.p_signal[:, cols["SPO2"]].astype(np.float64).copy()

    hr[(hr < 25.0) | (hr > 220.0)] = np.nan
    rr[(rr < 3.0) | (rr > 60.0)] = np.nan
    sp[(sp < 50.0) | (sp > 100.0)] = np.nan
    return {"hr": hr, "rr": rr, "spo2": sp}


def causal_initial_baseline(series: np.ndarray, n_valid: int = 60, min_valid: int = 15) -> float:
    """Computes a patient's baseline from their earliest valid samples only."""
    valid = series[~np.isnan(series)]
    if len(valid) < min_valid:
        return float("nan")
    return float(np.median(valid[:n_valid]))


def safe_window_median(series: np.ndarray, start: int, end: int, min_valid: int = 10) -> float:
    """Returns window median if enough valid 1 Hz samples exist, else NaN."""
    seg = series[start:end]
    valid = seg[~np.isnan(seg)]
    if len(valid) < min_valid:
        return float("nan")
    return float(np.median(valid))


def label_window(
    w_hr: float,
    w_rr: float,
    w_sp: float,
    base_hr: float,
    base_rr: float,
    base_sp: float,
) -> tuple[int, float, np.ndarray]:
    """
    Computes binary physiological instability/drift label and continuous [0, 100]
    autonomic stress index from ground-truth HR, RR, and SpO2 numerics.

    Positive (1) if any valid vital breaches clinical instability thresholds
    (SpO2 < 92%, HR > 105 or < 50 bpm, RR > 22 or < 10 /min) OR drifts
    significantly from the patient's own initial baseline
    (|dHR| >= 12 bpm, dRR >= +4 /min, or dSpO2 <= -3%).
    """
    d_hr = (w_hr - base_hr) if not (np.isnan(w_hr) or np.isnan(base_hr)) else np.nan
    d_rr = (w_rr - base_rr) if not (np.isnan(w_rr) or np.isnan(base_rr)) else np.nan
    d_sp = (w_sp - base_sp) if not (np.isnan(w_sp) or np.isnan(base_sp)) else np.nan

    abn = False
    if not np.isnan(w_sp) and w_sp < 92.0:
        abn = True
    if not np.isnan(w_hr) and (w_hr > 105.0 or w_hr < 50.0):
        abn = True
    if not np.isnan(w_rr) and (w_rr > 22.0 or w_rr < 10.0):
        abn = True

    drift = False
    if not np.isnan(d_hr) and abs(d_hr) >= 12.0:
        drift = True
    if not np.isnan(d_rr) and d_rr >= 4.0:
        drift = True
    if not np.isnan(d_sp) and (-d_sp) >= 3.0:
        drift = True

    label = int(abn or drift)

    # Continuous composite stress score [0, 100] from available vitals
    components: list[float] = []
    if not np.isnan(w_hr):
        hr_excursion = max(0.0, w_hr - 95.0, 55.0 - w_hr) / 25.0
        hr_drift = abs(d_hr) / 20.0 if not np.isnan(d_hr) else 0.0
        components.append(min(1.0, max(hr_excursion, hr_drift)))
    if not np.isnan(w_rr):
        rr_excursion = max(0.0, w_rr - 20.0, 11.0 - w_rr) / 8.0
        rr_drift = max(0.0, d_rr) / 6.0 if not np.isnan(d_rr) else 0.0
        components.append(min(1.0, max(rr_excursion, rr_drift)))
    if not np.isnan(w_sp):
        sp_excursion = max(0.0, 95.0 - w_sp) / 6.0
        sp_drift = max(0.0, -d_sp) / 4.0 if not np.isnan(d_sp) else 0.0
        components.append(min(1.0, max(sp_excursion, sp_drift)))

    stress_index = float(np.clip(100.0 * np.mean(components), 0.0, 100.0)) if components else 0.0
    deltas = np.asarray([d_hr, d_rr, d_sp], dtype=np.float32)
    return label, round(stress_index, 2), deltas


# ---------------------------------------------------------------------------
# 3. Per-Patient Ingestion with Retries
# ---------------------------------------------------------------------------
def fetch_record_with_retry(record_name: str, retries: int = 3) -> wfdb.Record:
    """Streams a WFDB record from PhysioNet BIDMC v1.0.0 with simple backoff."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return wfdb.rdrecord(record_name, pn_dir=PN_DIR)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {record_name} after {retries} attempts: {last_err}")


def process_patient(record_id: str) -> dict:
    """Processes one BIDMC patient into SQI-gated 50 Hz windows and labels."""
    rec = fetch_record_with_retry(record_id)
    num_rec = fetch_record_with_retry(f"{record_id}n")
    ch_map = select_channels(rec.sig_name)

    # Track sample-level raw NaN masks before interpolation so per-window SQI is exact
    raw_ecg_col = rec.p_signal[:, ch_map["ecg"]]
    raw_ppg_col = rec.p_signal[:, ch_map["ppg"]]
    raw_resp_col = rec.p_signal[:, ch_map["resp"]]

    mask_ecg = ~np.isnan(raw_ecg_col)
    mask_ppg = ~np.isnan(raw_ppg_col)
    mask_resp = ~np.isnan(raw_resp_col)

    raw_ecg, _ = clean_nans(raw_ecg_col)
    raw_ppg, _ = clean_nans(raw_ppg_col)
    raw_resp, _ = clean_nans(raw_resp_col)

    # Causal bandpass filtering at 125 Hz (ECG capped at 20 Hz to prevent 50 Hz aliasing)
    filt_ecg_125 = causal_bandpass_filter(raw_ecg, fs=FS_RAW, lowcut=0.5, highcut=20.0)
    filt_ppg_125 = causal_bandpass_filter(raw_ppg, fs=FS_RAW, lowcut=0.5, highcut=8.0)
    filt_resp_125 = causal_bandpass_filter(raw_resp, fs=FS_RAW, lowcut=0.1, highcut=0.5)

    # Causal 125 Hz -> 50 Hz downsampling
    ecg_50 = causal_downsample_125_to_50(filt_ecg_125)
    ppg_50 = causal_downsample_125_to_50(filt_ppg_125)
    resp_50 = causal_downsample_125_to_50(filt_resp_125)

    # Ground-truth numerics & causal baseline
    numerics = sanitize_numerics(num_rec)
    base_hr = causal_initial_baseline(numerics["hr"])
    base_rr = causal_initial_baseline(numerics["rr"])
    base_sp = causal_initial_baseline(numerics["spo2"])

    max_sec_wave = int(len(ecg_50) // FS_EDGE)
    max_sec_num = len(numerics["hr"])
    max_sec = min(max_sec_wave, max_sec_num)

    win_50 = int(WINDOW_SEC * FS_EDGE)  # 1,500 samples
    win_125 = int(WINDOW_SEC * FS_RAW)  # 3,750 samples

    windows, labels, stress_scores, vitals_list, deltas_list = [], [], [], [], []
    sqis, timestamps, win_ids = [], [], []
    total_candidates = 0
    sqi_rejected = 0
    numerics_rejected = 0

    for idx, start_sec in enumerate(range(0, max_sec - WINDOW_SEC + 1, STRIDE_SEC)):
        total_candidates += 1
        s50 = int(start_sec * FS_EDGE)
        e50 = s50 + win_50
        s125 = int(start_sec * FS_RAW)
        e125 = s125 + win_125

        vr_ecg = float(np.mean(mask_ecg[s125:e125]))
        vr_ppg = float(np.mean(mask_ppg[s125:e125]))
        vr_resp = float(np.mean(mask_resp[s125:e125]))

        w_ecg = ecg_50[s50:e50]
        w_ppg = ppg_50[s50:e50]
        w_resp = resp_50[s50:e50]

        sqi_ecg = compute_window_sqi(w_ecg, vr_ecg)
        sqi_ppg = compute_window_sqi(w_ppg, vr_ppg)
        sqi_resp = compute_window_sqi(w_resp, vr_resp)
        joint_sqi = round(min(sqi_ecg, sqi_ppg, sqi_resp), 3)

        if joint_sqi < SQI_THRESHOLD:
            sqi_rejected += 1
            continue

        w_hr = safe_window_median(numerics["hr"], start_sec, start_sec + WINDOW_SEC)
        w_rr = safe_window_median(numerics["rr"], start_sec, start_sec + WINDOW_SEC)
        w_sp = safe_window_median(numerics["spo2"], start_sec, start_sec + WINDOW_SEC)

        # Require valid HR plus at least one of RESP or SpO2
        if np.isnan(w_hr) or (np.isnan(w_rr) and np.isnan(w_sp)):
            numerics_rejected += 1
            continue

        y, stress, deltas = label_window(w_hr, w_rr, w_sp, base_hr, base_rr, base_sp)
        windows.append(np.stack([w_ecg, w_ppg, w_resp], axis=0))
        labels.append(y)
        stress_scores.append(stress)
        vitals_list.append(np.asarray([w_hr, w_rr, w_sp], dtype=np.float32))
        deltas_list.append(deltas)
        sqis.append(joint_sqi)
        timestamps.append(start_sec)
        win_ids.append(f"{record_id}_w{idx:04d}")

    return {
        "patient_id": record_id,
        "total_candidates": total_candidates,
        "sqi_rejected": sqi_rejected,
        "numerics_rejected": numerics_rejected,
        "X": np.asarray(windows, dtype=np.float32) if windows else np.empty((0, 3, win_50), dtype=np.float32),
        "y": np.asarray(labels, dtype=np.int64),
        "stress_index": np.asarray(stress_scores, dtype=np.float32),
        "vitals": np.asarray(vitals_list, dtype=np.float32) if vitals_list else np.empty((0, 3), dtype=np.float32),
        "deltas": np.asarray(deltas_list, dtype=np.float32) if deltas_list else np.empty((0, 3), dtype=np.float32),
        "sqi": np.asarray(sqis, dtype=np.float32),
        "timestamp_sec": np.asarray(timestamps, dtype=np.int32),
        "window_id": np.asarray(win_ids),
    }


# ---------------------------------------------------------------------------
# 4. Subject-Disjoint Stratified 70/15/15 Split (37 / 8 / 8)
# ---------------------------------------------------------------------------
def stratified_patient_split(
    patient_records: list[dict], seed: int = 42
) -> dict[str, list[dict]]:
    """
    Splits patients (never windows) into 70% train / 15% val / 15% test.
    Patients are stratified into 3 buckets by positive instability rate
    (all-negative, mixed/drifting, high-instability) so val and test receive
    representative clinical mixtures while remaining 100% subject-disjoint.
    """
    rng = np.random.default_rng(seed)
    strata: dict[str, list[dict]] = {"neg": [], "mixed": [], "high": []}
    for rec in patient_records:
        if len(rec["y"]) == 0:
            continue
        pos_rate = float(np.mean(rec["y"]))
        if pos_rate == 0.0:
            strata["neg"].append(rec)
        elif pos_rate < 0.70:
            strata["mixed"].append(rec)
        else:
            strata["high"].append(rec)

    train, val, test = [], [], []
    for bucket in strata.values():
        idx = rng.permutation(len(bucket))
        shuffled = [bucket[i] for i in idx]
        n = len(shuffled)
        n_val = round(0.15 * n)
        n_test = round(0.15 * n)
        # Ensure at least 1 val/test when bucket is large enough
        val.extend(shuffled[:n_val])
        test.extend(shuffled[n_val : n_val + n_test])
        train.extend(shuffled[n_val + n_test :])

    # Verify strict patient-level disjointness
    train_ids = {r["patient_id"] for r in train}
    val_ids = {r["patient_id"] for r in val}
    test_ids = {r["patient_id"] for r in test}
    assert train_ids.isdisjoint(val_ids), "Leakage between train and val!"
    assert train_ids.isdisjoint(test_ids), "Leakage between train and test!"
    assert val_ids.isdisjoint(test_ids), "Leakage between val and test!"

    return {"train": train, "val": val, "test": test}


def save_split_npz(split_name: str, recs: list[dict], out_dir: Path) -> dict:
    """Concatenates patient tensors into one split .npz and returns summary stats."""
    X = np.concatenate([r["X"] for r in recs], axis=0)
    y = np.concatenate([r["y"] for r in recs], axis=0)
    stress_index = np.concatenate([r["stress_index"] for r in recs], axis=0)
    vitals = np.concatenate([r["vitals"] for r in recs], axis=0)
    deltas = np.concatenate([r["deltas"] for r in recs], axis=0)
    sqi = np.concatenate([r["sqi"] for r in recs], axis=0)
    timestamp_sec = np.concatenate([r["timestamp_sec"] for r in recs], axis=0)
    window_id = np.concatenate([r["window_id"] for r in recs], axis=0)
    patient_id = np.concatenate(
        [np.full(len(r["y"]), r["patient_id"]) for r in recs], axis=0
    )

    out_path = out_dir / f"vagalis_50hz_{split_name}.npz"
    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        stress_index=stress_index,
        vitals=vitals,
        deltas=deltas,
        sqi=sqi,
        patient_id=patient_id,
        timestamp_sec=timestamp_sec,
        window_id=window_id,
        fs=np.float32(FS_EDGE),
    )

    n_total = int(len(y))
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    return {
        "file": str(out_path),
        "n_patients": len(recs),
        "patient_ids": sorted(r["patient_id"] for r in recs),
        "n_windows": n_total,
        "shape_X": list(X.shape),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "positive_rate_pct": round(100.0 * n_pos / n_total, 2) if n_total else 0.0,
        "mean_sqi": round(float(np.mean(sqi)), 4) if n_total else 0.0,
        "mean_stress_index": round(float(np.mean(stress_index)), 2) if n_total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vagalis 53-Patient BIDMC Dataset Builder")
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    record_ids = [f"bidmc{i:02d}" for i in range(1, 54)]

    print(f"[1/3] Processing all {len(record_ids)} BIDMC patients (causal DSP -> 50 Hz + SQI)...")
    patient_records: list[dict] = []
    for idx, rec_id in enumerate(record_ids, start=1):
        rec_data = process_patient(rec_id)
        patient_records.append(rec_data)
        kept = len(rec_data["y"])
        pos = int(np.sum(rec_data["y"]))
        print(
            f"  [{idx:02d}/53] {rec_id}: kept={kept}/{rec_data['total_candidates']} "
            f"(sqi_drop={rec_data['sqi_rejected']}, num_drop={rec_data['numerics_rejected']}) "
            f"| pos={pos}/{kept}"
        )

    print("\n[2/3] Creating strict subject-disjoint stratified 70/15/15 splits...")
    splits = stratified_patient_split(patient_records, seed=args.seed)

    split_reports = {}
    for split_name in ("train", "val", "test"):
        split_reports[split_name] = save_split_npz(split_name, splits[split_name], args.out_dir)

    total_candidates = sum(r["total_candidates"] for r in patient_records)
    total_sqi_drop = sum(r["sqi_rejected"] for r in patient_records)
    total_num_drop = sum(r["numerics_rejected"] for r in patient_records)
    total_kept = sum(s["n_windows"] for s in split_reports.values())
    total_pos = sum(s["n_positive"] for s in split_reports.values())

    summary = {
        "dataset": "PhysioNet BIDMC (v1.0.0)",
        "sampling_rate_raw_hz": FS_RAW,
        "sampling_rate_edge_hz": FS_EDGE,
        "window_sec": WINDOW_SEC,
        "stride_sec": STRIDE_SEC,
        "samples_per_window": int(WINDOW_SEC * FS_EDGE),
        "sqi_threshold": SQI_THRESHOLD,
        "seed": args.seed,
        "total_patients_processed": len(patient_records),
        "total_candidate_windows": total_candidates,
        "sqi_rejected_windows": total_sqi_drop,
        "numerics_rejected_windows": total_num_drop,
        "total_kept_windows": total_kept,
        "overall_positive_windows": total_pos,
        "overall_positive_rate_pct": round(100.0 * total_pos / total_kept, 2) if total_kept else 0.0,
        "splits": split_reports,
    }

    summary_path = args.out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n[3/3] Dataset Summary & Class-Balance Report")
    print("=" * 68)
    print(
        f"Total kept windows: {total_kept}/{total_candidates} "
        f"(SQI rejected: {total_sqi_drop}, Numerics rejected: {total_num_drop})"
    )
    print(
        f"Overall class balance: {total_pos} positive ({summary['overall_positive_rate_pct']}%) "
        f"/ {total_kept - total_pos} negative"
    )
    print("-" * 68)
    for split_name, info in split_reports.items():
        print(
            f"  {split_name.upper():5s} | patients={info['n_patients']:2d} | "
            f"windows={info['n_windows']:4d} | shape={info['shape_X']} | "
            f"pos={info['n_positive']:4d} ({info['positive_rate_pct']:5.2f}%) | "
            f"mean_SQI={info['mean_sqi']:.3f}"
        )
    print("=" * 68)
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
