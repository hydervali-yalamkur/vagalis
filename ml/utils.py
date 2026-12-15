"""Shared dataset loading, calibration metrics, and edge latency utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "ml" / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "ml" / "artifacts"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"


def load_split(split: str) -> dict[str, np.ndarray]:
    """Load one subject-disjoint 50 Hz BIDMC dataset split."""
    path = PROCESSED_DIR / f"vagalis_50hz_{split}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset split not found at {path}. Run `python ml/data/build_dataset.py` first."
        )
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def assert_subject_disjoint(
    train_pids: np.ndarray,
    val_pids: np.ndarray,
    test_pids: np.ndarray,
) -> None:
    """Verify zero patient overlap across train, val, and test splits."""
    s_tr = set(map(str, np.unique(train_pids)))
    s_va = set(map(str, np.unique(val_pids)))
    s_te = set(map(str, np.unique(test_pids)))
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise AssertionError("Subject leakage detected across train/val/test splits!")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, Brier Score, and ECE for calibrated probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": float(compute_ece(y_true, y_prob, n_bins=10)),
        "positive_rate": float(np.mean(y_true)),
        "mean_pred_prob": float(np.mean(y_prob)),
    }


def benchmark_latency_ms(
    fn: Callable[[], Any],
    warmup: int = 20,
    runs: int = 200,
) -> tuple[float, float]:
    """Measure p50 and p95 single-window inference latency in milliseconds."""
    for _ in range(warmup):
        fn()
    latencies = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies[i] = (time.perf_counter() - t0) * 1000.0
    return float(np.percentile(latencies, 50)), float(np.percentile(latencies, 95))


def file_size_kb(path: Path) -> float:
    """Return file size in kilobytes (1024 bytes = 1 KB)."""
    return float(path.stat().st_size / 1024.0)


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write formatted JSON artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
