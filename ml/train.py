"""Train TCNEdge on subject-disjoint BIDMC 50 Hz windows and fit Temperature Scaling.

Saves best checkpoint (selected strictly on val AUROC), post-hoc scalar temperature T
fitted on val NLL, and validation/test evaluation summary JSON.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.models.tcn_edge import TCNEdge, count_parameters
from ml.utils import (
    ARTIFACTS_DIR,
    assert_subject_disjoint,
    compute_classification_metrics,
    load_split,
    save_json,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _augment_batch(
    x: torch.Tensor, y: torch.Tensor, s: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply sensor gain jitter, noise, random time-cutout, and Mixup regularization."""
    bsz, _, length = x.shape
    gain = torch.empty((bsz, x.shape[1], 1), device=x.device).uniform_(0.80, 1.20)
    noise = torch.randn_like(x) * (0.05 * x.std(dim=-1, keepdim=True).clamp(min=1e-4))
    x_aug = x * gain + noise

    # Random 1.5s causal burst dropout (prevents memorizing exact training ECG morphology)
    cut_len = 75
    start_idx = int(torch.randint(0, max(1, length - cut_len), (1,)).item())
    x_aug[:, :, start_idx : start_idx + cut_len] = 0.0

    # Mixup regularization across training patients
    lam = float(np.random.beta(0.4, 0.4))
    perm = torch.randperm(bsz, device=x.device)
    x_mix = lam * x_aug + (1.0 - lam) * x_aug[perm]
    y_mix = lam * y + (1.0 - lam) * y[perm]
    s_mix = lam * s + (1.0 - lam) * s[perm]
    return x_mix, y_mix, s_mix


@torch.no_grad()
def predict_logits_and_stress(
    model: TCNEdge,
    X: np.ndarray,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference over a split returning (logits, stress_pred, attr)."""
    model.eval()
    logits_list, stress_list, attr_list = [], [], []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
        logit, stress, attr = model(xb)
        logits_list.append(logit.squeeze(-1).cpu().numpy())
        stress_list.append(stress.squeeze(-1).cpu().numpy())
        attr_list.append(attr.cpu().numpy())
    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(stress_list, axis=0),
        np.concatenate(attr_list, axis=0),
    )


def fit_temperature_scaling(val_logits: np.ndarray, val_y: np.ndarray) -> tuple[float, float]:
    """Optimize positive temperature T and logit bias b minimizing NLL strictly on val."""
    y_f = val_y.astype(np.float64)
    logits = val_logits.astype(np.float64)

    def nll(params: np.ndarray) -> float:
        t = np.exp(params[0])
        b = params[1]
        scaled = logits / t + b
        loss = np.maximum(scaled, 0.0) - scaled * y_f + np.log1p(np.exp(-np.abs(scaled)))
        return float(np.mean(loss))

    res = minimize(nll, x0=np.array([0.0, 0.0]), bounds=[(-4.0, 4.0), (-12.0, 12.0)])
    return float(np.exp(res.x[0])), float(res.x[1])


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _calibrate_and_evaluate(
    model: TCNEdge,
    best_state: dict[str, torch.Tensor],
    best_epoch: int,
    n_params: int,
    model_kwargs: dict,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    device: torch.device,
) -> dict:
    """Fit Temperature + Bias calibration on val, evaluate on test, and save artifacts."""
    val_logits, _, _ = predict_logits_and_stress(model, X_va, device=device)
    temperature, logit_bias = fit_temperature_scaling(val_logits, y_va)
    val_probs_uncal = sigmoid_np(val_logits)
    val_probs_cal = sigmoid_np(val_logits / temperature + logit_bias)

    val_uncal_m = compute_classification_metrics(y_va, val_probs_uncal)
    val_cal_m = compute_classification_metrics(y_va, val_probs_cal)

    test_logits, test_stress_pred, test_attr = predict_logits_and_stress(model, X_te, device=device)
    test_probs_uncal = sigmoid_np(test_logits)
    test_probs_cal = sigmoid_np(test_logits / temperature + logit_bias)
    test_uncal_m = compute_classification_metrics(y_te, test_probs_uncal)
    test_cal_m = compute_classification_metrics(y_te, test_probs_cal)
    test_stress_mae = float(np.mean(np.abs(test_stress_pred - s_te)))
    mean_attr = np.mean(test_attr, axis=0)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = ARTIFACTS_DIR / "tcn_edge_best.pt"
    torch.save(
        {
            "state_dict": best_state,
            "temperature": temperature,
            "logit_bias": logit_bias,
            "n_params": n_params,
            "best_epoch": best_epoch,
            "model_kwargs": model_kwargs,
        },
        ckpt_path,
    )

    summary = {
        "best_epoch": best_epoch,
        "n_params": n_params,
        "temperature": temperature,
        "logit_bias": logit_bias,
        "val_uncalibrated": val_uncal_m,
        "val_calibrated": val_cal_m,
        "test_uncalibrated": test_uncal_m,
        "test_calibrated": test_cal_m,
        "test_stress_mae": test_stress_mae,
        "test_mean_attribution": {
            "ecg": float(mean_attr[0]),
            "ppg": float(mean_attr[1]),
            "resp": float(mean_attr[2]),
        },
    }
    save_json(summary, ARTIFACTS_DIR / "tcn_training_summary.json")

    print(
        f"[TCN] Best epoch={best_epoch} | Calibration T={temperature:.4f}, bias={logit_bias:+.4f} | "
        f"Test Uncal Brier={test_uncal_m['brier_score']:.4f} ECE={test_uncal_m['ece']:.4f} -> "
        f"Cal Brier={test_cal_m['brier_score']:.4f} ECE={test_cal_m['ece']:.4f}"
    )
    print(
        f"[TCN] Test AUROC={test_cal_m['auroc']:.4f} AUPRC={test_cal_m['auprc']:.4f} "
        f"StressMAE={test_stress_mae:.2f} | Mean Attr (ECG/PPG/RESP)="
        f"{mean_attr[0]:.2f}/{mean_attr[1]:.2f}/{mean_attr[2]:.2f}"
    )
    return summary


def train_tcn(
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 5.0e-4,
    weight_decay: float = 5e-2,
    seed: int = 42,
    calibrate_only: bool = False,
) -> dict:
    """Train TCNEdge with patient-disjoint splits and validation temperature scaling."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Single-thread BLAS avoids OpenMP contention across depthwise Conv1d groups
        torch.set_num_threads(1)

    train_data = load_split("train")
    val_data = load_split("val")
    test_data = load_split("test")
    assert_subject_disjoint(
        train_data["patient_id"], val_data["patient_id"], test_data["patient_id"]
    )

    X_va = val_data["X"].astype(np.float32)
    y_va = val_data["y"].astype(np.int64)
    X_te = test_data["X"].astype(np.float32)
    y_te = test_data["y"].astype(np.int64)
    s_te = test_data["stress_index"].astype(np.float32)

    if calibrate_only:
        ckpt_path = ARTIFACTS_DIR / "tcn_edge_best.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = TCNEdge(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return _calibrate_and_evaluate(
            model=model,
            best_state=ckpt["state_dict"],
            best_epoch=ckpt["best_epoch"],
            n_params=ckpt["n_params"],
            model_kwargs=ckpt["model_kwargs"],
            X_va=X_va, y_va=y_va, X_te=X_te, y_te=y_te, s_te=s_te, device=device,
        )

    X_tr = train_data["X"].astype(np.float32)
    y_tr = train_data["y"].astype(np.float32)
    s_tr = train_data["stress_index"].astype(np.float32)
    s_va = val_data["stress_index"].astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(s_tr),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TCNEdge().to(device)
    n_params = count_parameters(model)
    if n_params >= 300_000:
        raise ValueError(f"TCNEdge param budget exceeded: {n_params} >= 300,000")

    bce_loss_fn = nn.BCEWithLogitsLoss()
    stress_loss_fn = nn.SmoothL1Loss(beta=5.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    print(f"[TCN] Training TCNEdge ({n_params:,} params) on {device} for {epochs} epochs...", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb, sb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device) * 0.94 + 0.03
            sb = sb.to(device)
            xb, yb, sb = _augment_batch(xb, yb, sb)
            yb = yb.unsqueeze(-1)
            sb = sb.unsqueeze(-1)

            optimizer.zero_grad(set_to_none=True)
            logit, stress_pred, _ = model(xb)
            loss_cls = bce_loss_fn(logit, yb)
            loss_reg = stress_loss_fn(stress_pred, sb) / 25.0
            loss = loss_cls + 0.35 * loss_reg
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)

        scheduler.step()
        train_loss = running_loss / len(X_tr)

        val_logits, val_stress_pred, _ = predict_logits_and_stress(model, X_va, device=device)
        val_probs = sigmoid_np(val_logits)
        val_m = compute_classification_metrics(y_va, val_probs)
        val_stress_mae = float(np.mean(np.abs(val_stress_pred - s_va)))

        # Composite selection score prioritizes val AUROC & AUPRC without peeking at test
        score = 0.7 * val_m["auroc"] + 0.3 * val_m["auprc"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
                f"val AUROC={val_m['auroc']:.4f} AUPRC={val_m['auprc']:.4f} "
                f"Brier={val_m['brier_score']:.4f} stress_MAE={val_stress_mae:.2f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    model_kwargs = {
        "stem_channels": 24,
        "tcn_channels": 64,
        "dilations": (1, 2, 4, 8),
        "kernel_size": 5,
        "dropout": 0.35,
    }
    return _calibrate_and_evaluate(
        model=model,
        best_state=best_state,
        best_epoch=best_epoch,
        n_params=n_params,
        model_kwargs=model_kwargs,
        X_va=X_va, y_va=y_va, X_te=X_te, y_te=y_te, s_te=s_te, device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vagalis causal TCNEdge with Temperature Scaling.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5.0e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    train_tcn(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        calibrate_only=args.calibrate_only,
    )


if __name__ == "__main__":
    main()
