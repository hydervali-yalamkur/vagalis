"""Lightweight Causal Depthwise-Separable Dilated 1D-TCN for Edge Inference.

Architecture conforms to docs/SYSTEM_DESIGN.md (ADR-002):
- Input tensor: [B, 3, 1500] (50 Hz causal filtered ECG, PPG, RESP)
- Causal per-channel stems + learned 3-channel attribution softmax gate
- 4-block causal depthwise-separable dilated 1D-TCN (d = [1, 2, 4, 8]) + GroupNorm
- Dual outputs: instability logit/prob, autonomic_stress_index [0, 100], and
  channel_attribution [B, 3] summing to 1.0.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """1D convolution with strictly causal left-only padding (zero future peek)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class ModalityStem(nn.Module):
    """Causal two-stage strided encoder for a single physiological channel (1500 -> 188).

    Takes concatenated [signal, |signal|] so rectified beat/breath envelopes complement
    raw polarity oscillations without extra temporal leakage.
    """

    def __init__(self, out_channels: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(2, 16, kernel_size=9, stride=4, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            CausalConv1d(16, out_channels, kernel_size=5, stride=2, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_env = torch.cat([x, torch.abs(x)], dim=1)
        return self.net(x_env)


class DepthwiseSeparableTCNBlock(nn.Module):
    """Causal dilated depthwise-separable residual block with GroupNorm."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.dw = CausalConv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(8, channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.act(self.norm1(self.dw(x)))
        h = self.drop(self.norm2(self.pw(h)))
        return self.act(h + residual)


class TCNEdge(nn.Module):
    """Compact causal 1D-TCN predicting instability, stress index, and attribution."""

    def __init__(
        self,
        stem_channels: int = 24,
        tcn_channels: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        kernel_size: int = 5,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.stems = nn.ModuleList([ModalityStem(stem_channels) for _ in range(3)])
        self.attn_scorer = nn.Sequential(
            nn.Linear(stem_channels * 3, 24),
            nn.ReLU(),
            nn.Linear(24, 3),
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(stem_channels * 3, tcn_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, tcn_channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([
            DepthwiseSeparableTCNBlock(
                channels=tcn_channels,
                kernel_size=kernel_size,
                dilation=d,
                dropout=dropout,
            )
            for d in dilations
        ])

        pooled_dim = tcn_channels * 2  # global average + (late half - early half) drift
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.stress_head = nn.Sequential(
            nn.Linear(pooled_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _standardize_per_channel(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + 1e-5)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (instability_logit, autonomic_stress_index, channel_attribution)."""
        x_norm = self._standardize_per_channel(x)

        # Independent causal modality stems [B, C_s, 250]
        f0 = self.stems[0](x_norm[:, 0:1, :])
        f1 = self.stems[1](x_norm[:, 1:2, :])
        f2 = self.stems[2](x_norm[:, 2:3, :])

        e_cat = torch.cat([f0.mean(dim=-1), f1.mean(dim=-1), f2.mean(dim=-1)], dim=-1)
        channel_attribution = torch.softmax(self.attn_scorer(e_cat), dim=-1)

        # Residual-safe modality gating before cross-channel fusion
        g0 = f0 * (0.5 + 1.5 * channel_attribution[:, 0:1].unsqueeze(-1))
        g1 = f1 * (0.5 + 1.5 * channel_attribution[:, 1:2].unsqueeze(-1))
        g2 = f2 * (0.5 + 1.5 * channel_attribution[:, 2:3].unsqueeze(-1))

        h = self.fusion(torch.cat([g0, g1, g2], dim=1))
        for block in self.blocks:
            h = block(h)

        # Global average + within-window causal trajectory (late half minus early half)
        global_avg = h.mean(dim=-1)
        half = h.shape[-1] // 2
        trend_delta = h[:, :, half:].mean(dim=-1) - h[:, :, :half].mean(dim=-1)
        pooled = torch.cat([global_avg, trend_delta], dim=-1)

        instability_logit = self.classifier(pooled)
        autonomic_stress_index = 100.0 * torch.sigmoid(self.stress_head(pooled))
        return instability_logit, autonomic_stress_index, channel_attribution


class CalibratedTCNEdge(nn.Module):
    """Deployment wrapper applying post-hoc Temperature + Bias Scaling for calibrated probabilities."""

    def __init__(self, base_model: TCNEdge, temperature: float = 1.0, logit_bias: float = 0.0) -> None:
        super().__init__()
        self.base_model = base_model
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float32))
        self.register_buffer("logit_bias", torch.tensor(float(logit_bias), dtype=torch.float32))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logit, stress_index, channel_attribution = self.base_model(x)
        instability_prob = torch.sigmoid(logit / self.temperature + self.logit_bias)
        return instability_prob, stress_index, channel_attribution


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = TCNEdge()
    n_params = count_parameters(model)
    dummy = torch.randn(1, 3, 1500)
    logit, stress, attr = model(dummy)
    print(f"TCNEdge params: {n_params:,} | logit={logit.shape}, stress={stress.shape}, attr={attr.shape}")
    print("Attribution sum:", float(attr.sum().item()))
