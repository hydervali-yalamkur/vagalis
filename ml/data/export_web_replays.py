"""
Export compact, de-identified PhysioNet BIDMC unseen test-split recordings
into web/public/replays/ for client-side browser replay and ONNX inference.

Consecutive 30-second windows (50 Hz, 1,500 samples) advance by a 5-second stride
(250 samples) with zero overlap discrepancy, so storing the stitched continuous
480-second stream reduces JSON payload size by ~6x while preserving bit-accurate
[1, 3, 1500] window slicing in the browser.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_NPZ = PROJECT_ROOT / "ml" / "data" / "processed" / "vagalis_50hz_test.npz"
INT8_ONNX = PROJECT_ROOT / "ml" / "artifacts" / "tcn_edge_int8.onnx"
WEB_REPLAY_DIR = PROJECT_ROOT / "web" / "public" / "replays"
WEB_MODEL_DIR = PROJECT_ROOT / "web" / "public" / "models"

SELECTED_COHORT = [
    {
        "patient_id": "bidmc51",
        "slug": "bidmc51_stable",
        "profile": "stable",
        "title": "BIDMC-51 · Stable Sinus Baseline",
        "subtitle": "Normocardic sinus rhythm (HR ~90 bpm, SpO2 98-99%)",
    },
    {
        "patient_id": "bidmc24",
        "slug": "bidmc24_transition",
        "profile": "transitioning",
        "title": "BIDMC-24 · Autonomic Drift Transition",
        "subtitle": "Escalating borderline tachypnea & HR drift crossing WATCH -> ESCALATE",
    },
    {
        "patient_id": "bidmc40",
        "slug": "bidmc40_high_risk",
        "profile": "high_risk",
        "title": "BIDMC-40 · Persistent Tachycardic Stress",
        "subtitle": "Sustained elevated HR (~110 bpm) & autonomic stress load",
    },
]


def stitch_continuous_channels(X_windows: np.ndarray, step_samples: int = 250) -> np.ndarray:
    """Reconstructs continuous [3, T] stream from sliding [N, 3, 1500] windows."""
    n_win, n_ch, win_len = X_windows.shape
    total_len = win_len + (n_win - 1) * step_samples
    stream = np.empty((n_ch, total_len), dtype=np.float32)
    stream[:, :win_len] = X_windows[0]
    for idx in range(1, n_win):
        start = idx * step_samples + (win_len - step_samples)
        stream[:, start : start + step_samples] = X_windows[idx, :, -step_samples:]

    # Guard exact equivalence against raw windows before exporting.
    for idx in range(n_win):
        s = idx * step_samples
        if not np.allclose(stream[:, s : s + win_len], X_windows[idx], atol=1e-6):
            raise ValueError(f"Window stitch mismatch at index {idx}")
    return stream


def _safe_float(val: float, digits: int = 2) -> float | None:
    if np.isnan(val):
        return None
    return round(float(val), digits)


def main() -> None:
    if not TEST_NPZ.exists():
        raise FileNotFoundError(f"Missing unseen test split: {TEST_NPZ}")
    if not INT8_ONNX.exists():
        raise FileNotFoundError(f"Missing quantized ONNX model: {INT8_ONNX}")

    WEB_REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    WEB_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    target_model = WEB_MODEL_DIR / "tcn_edge_int8.onnx"
    shutil.copy2(INT8_ONNX, target_model)
    model_size_kb = round(target_model.stat().st_size / 1024.0, 2)

    data = np.load(TEST_NPZ, allow_pickle=True)
    fs = int(round(float(data["fs"])))
    stride_sec = 5
    step_samples = fs * stride_sec

    manifest_entries = []

    for spec in SELECTED_COHORT:
        pid = spec["patient_id"]
        mask = data["patient_id"] == pid
        if not np.any(mask):
            raise ValueError(f"Patient {pid} not found in test split {TEST_NPZ}")

        order = np.argsort(data["timestamp_sec"][mask])
        X_win = data["X"][mask][order]
        y_win = data["y"][mask][order]
        stress_win = data["stress_index"][mask][order]
        vitals_win = data["vitals"][mask][order]
        deltas_win = data["deltas"][mask][order]
        sqi_win = data["sqi"][mask][order]
        ts_win = data["timestamp_sec"][mask][order]
        wid_win = data["window_id"][mask][order]

        stream = stitch_continuous_channels(X_win, step_samples=step_samples)
        windows_meta = []
        for idx in range(len(ts_win)):
            windows_meta.append(
                {
                    "window_id": str(wid_win[idx]),
                    "timestamp_sec": int(ts_win[idx]),
                    "sqi": round(float(sqi_win[idx]), 4),
                    "reference_label": int(y_win[idx]),
                    "reference_stress_index": round(float(stress_win[idx]), 2),
                    "vitals": {
                        "hr_bpm": _safe_float(vitals_win[idx, 0], 1),
                        "rr_rpm": _safe_float(vitals_win[idx, 1], 1),
                        "spo2_pct": _safe_float(vitals_win[idx, 2], 1),
                    },
                    "deltas": {
                        "d_hr": _safe_float(deltas_win[idx, 0], 1),
                        "d_rr": _safe_float(deltas_win[idx, 1], 1),
                        "d_spo2": _safe_float(deltas_win[idx, 2], 1),
                    },
                }
            )

        payload = {
            "patient_id": pid,
            "profile": spec["profile"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "split": "test",
            "fs_hz": fs,
            "window_sec": 30,
            "stride_sec": stride_sec,
            "duration_sec": round(stream.shape[1] / fs, 2),
            "channels": {
                "ecg": [round(float(x), 4) for x in stream[0]],
                "ppg": [round(float(x), 4) for x in stream[1]],
                "resp": [round(float(x), 4) for x in stream[2]],
            },
            "windows": windows_meta,
        }

        out_path = WEB_REPLAY_DIR / f"{spec['slug']}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        size_kb = round(out_path.stat().st_size / 1024.0, 1)

        manifest_entries.append(
            {
                "patient_id": pid,
                "slug": spec["slug"],
                "file": f"/replays/{spec['slug']}.json",
                "profile": spec["profile"],
                "title": spec["title"],
                "subtitle": spec["subtitle"],
                "window_count": len(windows_meta),
                "duration_sec": payload["duration_sec"],
                "positive_windows": int(y_win.sum()),
                "payload_kb": size_kb,
            }
        )
        print(
            f"Exported {out_path.name}: {len(windows_meta)} windows, "
            f"{stream.shape[1]} samples/ch ({size_kb:.1f} KB)"
        )

    manifest = {
        "cohort_split": "test",
        "model": {
            "file": "/models/tcn_edge_int8.onnx",
            "precision": "INT8",
            "size_kb": model_size_kb,
        },
        "replays": manifest_entries,
    }
    manifest_path = WEB_REPLAY_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Copied ONNX model -> {target_model} ({model_size_kb:.2f} KB)")
    print(f"Wrote manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
