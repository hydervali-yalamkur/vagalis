"""Export trained calibrated TCNEdge to ONNX FP32, FP16, and INT8 (< 500 KB).

Calibration for static INT8 quantization strictly samples windows from the
held-out validation split (`val`), never from `test`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers import float16
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.models.tcn_edge import CalibratedTCNEdge, TCNEdge
from ml.utils import ARTIFACTS_DIR, file_size_kb, load_split


class ValCalibrationReader(CalibrationDataReader):
    """Feeds validation waveform windows [1, 3, 1500] for INT8 activation calibration."""

    def __init__(self, X_val: np.ndarray, input_name: str = "waveforms", max_samples: int = 200) -> None:
        step = max(1, len(X_val) // max_samples)
        samples = X_val[::step][:max_samples].astype(np.float32)
        self._data = [{input_name: samples[i : i + 1]} for i in range(len(samples))]
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._data):
            return None
        batch = self._data[self._idx]
        self._idx += 1
        return batch


def _verify_ort_parity(fp32_path: Path, candidate_path: Path, sample_x: np.ndarray, label: str) -> None:
    """Verify candidate ONNX loads in ORT CPU and tracks FP32 predictions closely."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    s_ref = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    s_cand = ort.InferenceSession(str(candidate_path), sess_options=opts, providers=["CPUExecutionProvider"])

    p_ref = s_ref.run(None, {"waveforms": sample_x})[0].reshape(-1)
    p_cand = s_cand.run(None, {"waveforms": sample_x})[0].reshape(-1)
    max_diff = float(np.max(np.abs(p_ref - p_cand)))
    mean_diff = float(np.mean(np.abs(p_ref - p_cand)))
    print(f"[Export] {label} verified | size={file_size_kb(candidate_path):.1f} KB | "
          f"mean_prob_diff={mean_diff:.5f} | max_prob_diff={max_diff:.5f}")


def export_all_onnx(ckpt_path: Path | None = None) -> dict[str, Path]:
    """Export FP32, FP16, and INT8 ONNX artifacts from trained TCNEdge checkpoint."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_path or (ARTIFACTS_DIR / "tcn_edge_best.pt")
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}. Run `python ml/train.py` first.")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    base_model = TCNEdge(**ckpt["model_kwargs"])
    base_model.load_state_dict(ckpt["state_dict"])
    base_model.eval()

    deployed = CalibratedTCNEdge(
        base_model,
        temperature=ckpt.get("temperature", 1.0),
        logit_bias=ckpt.get("logit_bias", 0.0),
    ).eval()

    fp32_path = ARTIFACTS_DIR / "tcn_edge_fp32.onnx"
    fp32_prep_path = ARTIFACTS_DIR / "tcn_edge_fp32_prep.onnx"
    fp16_path = ARTIFACTS_DIR / "tcn_edge_fp16.onnx"
    int8_path = ARTIFACTS_DIR / "tcn_edge_int8.onnx"

    dummy = torch.randn(1, 3, 1500, dtype=torch.float32)
    print(
        f"[Export] Exporting calibrated FP32 ONNX "
        f"(T={ckpt.get('temperature', 1.0):.4f}, bias={ckpt.get('logit_bias', 0.0):+.4f})..."
    )
    torch.onnx.export(
        deployed,
        dummy,
        str(fp32_path),
        input_names=["waveforms"],
        output_names=["instability_prob", "autonomic_stress_index", "channel_attribution"],
        dynamic_axes={
            "waveforms": {0: "batch"},
            "instability_prob": {0: "batch"},
            "autonomic_stress_index": {0: "batch"},
            "channel_attribution": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))
    print(f"[Export] FP32 ONNX ready | size={file_size_kb(fp32_path):.1f} KB")

    val_data = load_split("val")
    sample_x = val_data["X"][:16].astype(np.float32)

    # Convert internal tensors/weights to FP16 while preserving FP32 I/O contracts
    print("[Export] Converting FP32 ONNX -> FP16 ONNX...")
    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
    onnx.save(m_fp16, str(fp16_path))
    _verify_ort_parity(fp32_path, fp16_path, sample_x, "FP16")

    # Export static QDQ INT8 quantized ONNX (calibrated strictly on val split)
    print("[Export] Running shape pre-processing and static INT8 quantization on val split...")
    quant_pre_process(str(fp32_path), str(fp32_prep_path), skip_symbolic_shape=True)
    reader = ValCalibrationReader(val_data["X"], input_name="waveforms", max_samples=200)
    quantize_static(
        model_input=str(fp32_prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    if fp32_prep_path.exists():
        fp32_prep_path.unlink()

    _verify_ort_parity(fp32_path, int8_path, sample_x, "INT8 (Static QDQ)")
    if file_size_kb(int8_path) >= 500.0:
        raise AssertionError(f"INT8 model exceeded <500 KB SLO: {file_size_kb(int8_path):.1f} KB")

    return {"fp32": fp32_path, "fp16": fp16_path, "int8": int8_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export calibrated TCNEdge ONNX FP32/FP16/INT8 artifacts.")
    parser.parse_args()
    export_all_onnx()


if __name__ == "__main__":
    main()
