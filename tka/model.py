"""Shared causal convolution bank with three alternative kernel fusion rules."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ForecastModel(nn.Module):
    def __init__(self, features=7, channels=16, kernels=(3, 7, 25), horizon=24,
                 fusion="attention", forecast_mode="direct", zero_init_head=False,
                 temporal_pooling="mean"):
        super().__init__()
        if fusion not in {"average", "gating", "attention"}:
            raise ValueError(f"Unknown fusion: {fusion}")
        if forecast_mode not in {"direct", "residual"}:
            raise ValueError(f"Unknown forecast mode: {forecast_mode}")
        if temporal_pooling not in {"mean", "mean_last"}:
            raise ValueError(f"Unknown temporal pooling: {temporal_pooling}")
        if channels < 1 or horizon < 1 or not kernels or any(k < 1 for k in kernels):
            raise ValueError("Channels, horizon, and kernels must be positive.")
        self.fusion, self.kernels = fusion, tuple(kernels)
        self.forecast_mode = forecast_mode
        self.temporal_pooling = temporal_pooling
        self.branches = nn.ModuleList([nn.Conv1d(features, channels, k) for k in kernels])
        if fusion == "gating":
            # SK-inspired: summed branch context -> per-channel kernel weights.
            # This is a lightweight temporal adaptation, not an exact SKNet replica.
            self.gate = nn.Sequential(nn.Linear(channels, channels), nn.GELU(),
                                      nn.Linear(channels, len(kernels) * channels))
        if fusion == "attention":
            self.qkv = nn.Linear(channels, 3 * channels)
            self.projection = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.head = nn.Linear(channels * (2 if temporal_pooling == "mean_last" else 1), horizon)
        if zero_init_head:
            # Start residual forecasts at persistence; support matched zero-head controls.
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def fuse(self, z):
        # z: [batch, time, kernel, channel]. Attention scores: [B,T,K,K].
        if self.fusion == "average":
            return z.mean(dim=2)
        if self.fusion == "gating":
            logits = self.gate(z.sum(dim=2)).reshape_as(z)
            return (logits.softmax(dim=2) * z).sum(dim=2)
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(dim=-1)
        attended = self.projection(weights @ v)
        return (z + attended).mean(dim=2)

    def pool_features(self, features):
        average = features.mean(dim=1)
        if self.temporal_pooling == "mean_last":
            return torch.cat([average, features[:, -1]], dim=-1)
        return average

    def forward(self, x):
        # ETTh1 preprocessing fixes OT as the last input feature.
        last_temperature = x[:, -1, -1:]
        # Left padding makes every branch causal and keeps the time length fixed.
        x = x.transpose(1, 2)
        z = torch.stack([F.gelu(conv(F.pad(x, (width - 1, 0)))).transpose(1, 2)
                         for conv, width in zip(self.branches, self.kernels)], dim=2)
        # Pool historical fused features to use the entire context for direct H-step output.
        fused = self.pool_features(self.norm(self.fuse(z)))
        output = self.head(fused)
        if self.forecast_mode == "residual":
            output = last_temperature + output
        return output
