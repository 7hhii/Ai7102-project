"""Shared causal convolution bank with three alternative kernel fusion rules."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def daily_profile(oil_history, horizon, profile_hours=None):
    """Average the observed oil temperature at the same hour on each preceding day."""
    if oil_history.shape[1] < 24 or oil_history.shape[1] % 24:
        raise ValueError("Daily profiles require complete 24-hour input days")
    if profile_hours is not None:
        if type(profile_hours) is not int or not 24 <= profile_hours <= oil_history.shape[1] or profile_hours % 24:
            raise ValueError("profile_hours must specify complete days within the input history")
        oil_history = oil_history[:, -profile_hours:]
    by_hour = oil_history.reshape(oil_history.shape[0], -1, 24).mean(dim=1)
    hours = torch.arange(horizon, device=oil_history.device) % 24
    return by_hour[:, hours]


class ForecastModel(nn.Module):
    def __init__(self, features=7, channels=16, kernels=(3, 7, 25), horizon=24,
                 fusion="attention", forecast_mode="direct", zero_init_head=False,
                 temporal_pooling="mean", profile_hours=None, attention_weights="learned"):
        super().__init__()
        if fusion not in {"average", "gating", "attention"}:
            raise ValueError(f"Unknown fusion: {fusion}")
        if forecast_mode not in {"direct", "residual", "daily_profile"}:
            raise ValueError(f"Unknown forecast mode: {forecast_mode}")
        if temporal_pooling not in {"mean", "mean_last"}:
            raise ValueError(f"Unknown temporal pooling: {temporal_pooling}")
        if channels < 1 or horizon < 1 or not kernels or any(k < 1 for k in kernels):
            raise ValueError("Channels, horizon, and kernels must be positive.")
        self.fusion, self.kernels = fusion, tuple(kernels)
        self.forecast_mode = forecast_mode
        if attention_weights not in {"learned", "uniform"}:
            raise ValueError("attention_weights must be learned or uniform")
        self.attention_weights = attention_weights
        self.profile_hours = profile_hours
        self.temporal_pooling = temporal_pooling
        self.branches = nn.ModuleList([nn.Conv1d(features, channels, k) for k in kernels])
        if fusion == "gating":
            # SK-inspired per-channel softmax weights over kernels.
            self.gate = nn.Sequential(nn.Linear(channels, channels), nn.GELU(),
                                      nn.Linear(channels, len(kernels) * channels))
        if fusion == "attention":
            self.qkv = nn.Linear(channels, 3 * channels)
            self.projection = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.head = nn.Linear(channels * (2 if temporal_pooling == "mean_last" else 1), horizon)
        if zero_init_head:
            # A zero residual head starts at persistence.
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
        if self.attention_weights == "uniform":
            count = z.size(2)
            weights = v.new_full((*v.shape[:-1], count), 1. / count)
        else:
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
        fused = self.pool_features(self.norm(self.fuse(z)))
        output = self.head(fused)
        if self.forecast_mode == "residual":
            output = last_temperature + output
        elif self.forecast_mode == "daily_profile":
            typical = daily_profile(x[:, -1, :], output.shape[1], self.profile_hours)
            output = last_temperature + output.clamp(0., 1.) * (typical - last_temperature)
        return output
