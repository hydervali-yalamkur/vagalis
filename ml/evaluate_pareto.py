"""Evaluate Random Forest & quantized TCNEdge variants on unseen test split.

Measures AUROC, AUPRC, Brier Score, ECE, artifact size (KB), and single-window
([1, 3, 1500]) p50/p95 CPU latency across all models, writes reproducible results
to benchmarks/results.json, and renders benchmarks/pareto_benchmark.png.
"""

from __future__ import annotations

import argparse
import os
import pickle
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.models.baseline_rf import extract_features_batch, extract_window_features, train_and_evaluate_rf
from ml.utils import (
    ARTIFACTS_DIR,
    BENCHMARKS_DIR,
    assert_subject_disjoint,
    benchmark_latency_ms,
    compute_classification_metrics,
    file_size_kb,
    load_split,
    save_json,
)


def _eval_onnx_model(
    model_path: Path,
    name: str,
    model_key: str,
    precision: str,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    stress_test: np.ndarray,
) -> dict:
    """Evaluate one ONNX model across val/test splits and single-window latency."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _run_batch(X_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs_l, stress_l, attr_l = [], [], []
        for start in range(0, len(X_arr), 128):
            xb = X_arr[start : start + 128].astype(np.float32)
            p, s, a = sess.run(None, {"waveforms": xb})
            probs_l.append(p.reshape(-1))
            stress_l.append(s.reshape(-1))
            attr_l.append(a)
        return (
            np.concatenate(probs_l, axis=0),
            np.concatenate(stress_l, axis=0),
            np.concatenate(attr_l, axis=0),
        )

    val_prob, _, _ = _run_batch(X_val)
    test_prob, test_stress, test_attr = _run_batch(X_test)

    val_metrics = compute_classification_metrics(y_val, val_prob)
    test_metrics = compute_classification_metrics(y_test, test_prob)
    stress_mae = float(np.mean(np.abs(test_stress - stress_test)))
    mean_attr = np.mean(test_attr, axis=0)

    sample = X_test[0:1].astype(np.float32)
    p50_ms, p95_ms = benchmark_latency_ms(
        lambda: sess.run(None, {"waveforms": sample}),
        warmup=30,
        runs=300,
    )
    size_kb = file_size_kb(model_path)

    print(
        f"[Pareto] {name:<32s} | Size={size_kb:7.1f} KB | "
        f"p50={p50_ms:5.2f} ms p95={p95_ms:5.2f} ms | "
        f"Test AUROC={test_metrics['auroc']:.4f} AUPRC={test_metrics['auprc']:.4f} "
        f"Brier={test_metrics['brier_score']:.4f} ECE={test_metrics['ece']:.4f}"
    )

    return {
        "name": name,
        "model_key": model_key,
        "precision": precision,
        "artifact_path": str(model_path.relative_to(REPO_ROOT)),
        "size_kb": round(size_kb, 2),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "val": {k: round(v, 5) for k, v in val_metrics.items()},
        "test": {k: round(v, 5) for k, v in test_metrics.items()},
        "test_stress_mae": round(stress_mae, 3),
        "test_mean_attribution": {
            "ecg": round(float(mean_attr[0]), 4),
            "ppg": round(float(mean_attr[1]), 4),
            "resp": round(float(mean_attr[2]), 4),
        },
    }


def _eval_rf_from_artifact(
    rf_path: Path,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Load saved Random Forest baseline or train fresh if missing, and benchmark."""
    if not rf_path.exists():
        raw = train_and_evaluate_rf(save_artifact=True)
        return {
            "name": raw["name"],
            "model_key": raw["model_key"],
            "precision": raw["precision"],
            "artifact_path": raw["artifact_path"],
            "size_kb": round(raw["size_kb"], 2),
            "p50_ms": round(raw["p50_ms"], 3),
            "p95_ms": round(raw["p95_ms"], 3),
            "val": {k: round(v, 5) for k, v in raw["val"].items()},
            "test": {k: round(v, 5) for k, v in raw["test"].items()},
            "n_features": raw["n_features"],
        }

    with open(rf_path, "rb") as f:
        payload = pickle.load(f)
    clf = payload["model"]
    clf.n_jobs = 1

    F_va = extract_features_batch(X_val)
    F_te = extract_features_batch(X_test)
    val_prob = clf.predict_proba(F_va)[:, 1]
    test_prob = clf.predict_proba(F_te)[:, 1]

    val_metrics = compute_classification_metrics(y_val, val_prob)
    test_metrics = compute_classification_metrics(y_test, test_prob)

    sample = X_test[0]
    p50_ms, p95_ms = benchmark_latency_ms(
        lambda: clf.predict_proba(extract_window_features(sample).reshape(1, -1)),
        warmup=20,
        runs=150,
    )
    size_kb = file_size_kb(rf_path)

    print(
        f"[Pareto] {'Random Forest (Feature Baseline)':<32s} | Size={size_kb:7.1f} KB | "
        f"p50={p50_ms:5.2f} ms p95={p95_ms:5.2f} ms | "
        f"Test AUROC={test_metrics['auroc']:.4f} AUPRC={test_metrics['auprc']:.4f} "
        f"Brier={test_metrics['brier_score']:.4f} ECE={test_metrics['ece']:.4f}"
    )

    return {
        "name": "Random Forest (Feature Baseline)",
        "model_key": "random_forest_baseline",
        "precision": "FP64 (sklearn)",
        "artifact_path": str(rf_path.relative_to(REPO_ROOT)),
        "size_kb": round(size_kb, 2),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "val": {k: round(v, 5) for k, v in val_metrics.items()},
        "test": {k: round(v, 5) for k, v in test_metrics.items()},
        "n_features": int(payload["n_features"]),
    }


def _plot_pareto(models: list[dict], out_path: Path) -> None:
    """Create 2-panel Pareto trade-off chart (Latency vs AUROC + Calibration/Size)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)

    colors = ["#64748b", "#2563eb", "#0891b2", "#059669"]
    markers = ["s", "o", "^", "D"]

    # Non-overlapping label offsets for the tight FP32/FP16/INT8 Pareto cluster
    ann_offsets = [
        (-1.2, 0.013),   # Random Forest
        (1.3, 0.008),    # TCN FP32
        (1.3, -0.008),   # TCN FP16
        (1.3, 0.022),    # TCN INT8
    ]
    for idx, m in enumerate(models):
        p95 = m["p95_ms"]
        auroc = m["test"]["auroc"]
        kb = m["size_kb"]
        bubble_size = max(110.0, min(900.0, np.sqrt(kb) * 18.0))
        ax1.scatter(
            p95,
            auroc,
            s=bubble_size,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            alpha=0.88,
            edgecolors="#0f172a",
            linewidths=1.2,
            zorder=4,
            label=f"{m['name']} ({kb:.0f} KB)",
        )
        dx, dy = ann_offsets[idx % len(ann_offsets)]
        ax1.annotate(
            f"{m['precision']} ({kb:.0f} KB, {auroc:.3f})",
            xy=(p95, auroc),
            xytext=(p95 + dx, auroc + dy),
            fontsize=8.3,
            fontweight="bold",
            color="#1e293b",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.9},
        )

    ax1.axvline(10.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Edge SLO (< 10 ms p95)")
    ax1.set_title("Edge Pareto Frontier: p95 Latency vs. Test AUROC", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Single-Window [1, 3, 1500] p95 CPU Latency (ms) — lower is better")
    ax1.set_ylabel("Unseen Test AUROC — higher is better")
    all_aurocs = [m["test"]["auroc"] for m in models]
    ax1.set_ylim(max(0.5, min(all_aurocs) - 0.05), min(1.0, max(all_aurocs) + 0.045))
    ax1.set_xlim(-0.3, max(11.0, max(m["p95_ms"] for m in models) + 2.2))
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, markerscale=0.45)

    # Panel 2: Calibration (Brier / ECE) & Size compression comparison
    labels = [m["name"].replace("TCNEdge ", "TCN\n").replace(" (Feature Baseline)", "\nBaseline") for m in models]
    x = np.arange(len(models))
    width = 0.34
    brier_vals = [m["test"]["brier_score"] for m in models]
    ece_vals = [m["test"]["ece"] for m in models]

    bars1 = ax2.bar(x - width / 2, brier_vals, width, label="Brier Score (lower is better)", color="#3b82f6", alpha=0.88)
    bars2 = ax2.bar(x + width / 2, ece_vals, width, label="ECE Calibration Error (lower is better)", color="#10b981", alpha=0.88)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)

    ax2.set_title("Probability Calibration & Compactness on Held-Out Cohort", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Calibration Error (0 = perfect)")
    ax2.set_ylim(0.0, max(max(brier_vals), max(ece_vals)) + 0.045)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Vagalis Phase 2: Subject-Disjoint BIDMC Test Evaluation (8 Held-Out Patients, 728 Windows)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def run_benchmark() -> dict:
    """Run full Phase 2 Pareto evaluation and save results.json + Pareto PNG."""
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    assert_subject_disjoint(train["patient_id"], val["patient_id"], test["patient_id"])

    X_va, y_va = val["X"], val["y"]
    X_te, y_te, s_te = test["X"], test["y"], test["stress_index"]

    rf_entry = _eval_rf_from_artifact(ARTIFACTS_DIR / "baseline_rf.pkl", X_va, y_va, X_te, y_te)
    fp32_entry = _eval_onnx_model(
        ARTIFACTS_DIR / "tcn_edge_fp32.onnx",
        "TCNEdge (ONNX FP32)",
        "tcn_edge_fp32",
        "FP32",
        X_va, y_va, X_te, y_te, s_te,
    )
    fp16_entry = _eval_onnx_model(
        ARTIFACTS_DIR / "tcn_edge_fp16.onnx",
        "TCNEdge (ONNX FP16)",
        "tcn_edge_fp16",
        "FP16",
        X_va, y_va, X_te, y_te, s_te,
    )
    int8_entry = _eval_onnx_model(
        ARTIFACTS_DIR / "tcn_edge_int8.onnx",
        "TCNEdge (ONNX INT8)",
        "tcn_edge_int8",
        "INT8",
        X_va, y_va, X_te, y_te, s_te,
    )

    models = [rf_entry, fp32_entry, fp16_entry, int8_entry]

    summary_path = ARTIFACTS_DIR / "tcn_training_summary.json"
    tcn_meta = {}
    if summary_path.exists():
        import json

        tcn_meta = json.loads(summary_path.read_text(encoding="utf-8"))

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "ort_provider": "CPUExecutionProvider (intra_op_threads=1)",
        },
        "dataset": {
            "cohort": "PhysioNet BIDMC 50 Hz (Subject-Disjoint)",
            "val_windows": int(len(y_va)),
            "test_windows": int(len(y_te)),
            "test_positive_rate": round(float(np.mean(y_te)), 5),
            "test_patients": sorted(set(map(str, np.unique(test["patient_id"])))),
        },
        "tcn_training": {
            "n_params": tcn_meta.get("n_params"),
            "best_epoch": tcn_meta.get("best_epoch"),
            "calibration_temperature": round(float(tcn_meta.get("temperature", 1.0)), 5),
        },
        "slos": {
            "int8_size_limit_kb": 500.0,
            "int8_size_kb": int8_entry["size_kb"],
            "int8_size_pass": bool(int8_entry["size_kb"] < 500.0),
            "p95_latency_limit_ms": 10.0,
            "int8_p95_ms": int8_entry["p95_ms"],
            "int8_latency_pass": bool(int8_entry["p95_ms"] < 10.0),
        },
        "models": models,
    }

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(payload, BENCHMARKS_DIR / "results.json")
    _plot_pareto(models, BENCHMARKS_DIR / "pareto_benchmark.png")
    print(f"[Pareto] Saved {BENCHMARKS_DIR / 'results.json'} and {BENCHMARKS_DIR / 'pareto_benchmark.png'}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vagalis Phase 2 Pareto evaluation.")
    parser.parse_args()
    run_benchmark()


if __name__ == "__main__":
    main()
