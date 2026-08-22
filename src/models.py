"""
Deep Neural Network Architectures and Baseline Models for Multi-Horizon Thermal Forecasting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class Chomp1d(nn.Module):
    """Trims padding to guarantee strict temporal causality."""
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class DilatedTemporalBlock(nn.Module):
    """
    Dilated Causal 1D Convolution Block with residual skip connection.
    Expands receptive field exponentially without losing temporal resolution.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.downsample is None else self.downsample(x)
        out = self.drop1(self.act1(self.norm1(self.chomp1(self.conv1(x)))))
        out = self.drop2(self.act2(self.norm2(self.chomp2(self.conv2(out)))))
        return F.gelu(out + res)


class DilatedTCN(nn.Module):
    """
    1D Dilated Temporal Convolutional Network (TCN) for Multi-Horizon Forecasting.
    Input shape: (batch_size, num_features, sequence_length)
    Output shape: (batch_size, forecast_horizon)
    """
    def __init__(
        self,
        num_features: int,
        num_channels: List[int] = [32, 64, 128],
        kernel_size: int = 3,
        dropout: float = 0.15,
        forecast_horizon: int = 24,
    ):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = num_features if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers.append(DilatedTemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout))

        self.temporal_encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(num_channels[-1], 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.temporal_encoder(x)  # (B, C_last, T)
        last_step = feat_map[:, :, -1]      # Extract final temporal receptive state
        out = self.head(last_step)
        return F.relu(out)  # Heating kWh is non-negative


class DeepResidualMLP(nn.Module):
    """
    Deep Residual Multi-Layer Perceptron (ResMLP).
    Flattens spatial-temporal input and processes through stacked residual blocks.
    """
    def __init__(self, num_features: int, window_size: int, hidden_dim: int = 128, num_blocks: int = 3, forecast_horizon: int = 24, dropout: float = 0.15):
        super().__init__()
        in_dim = num_features * window_size
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            for _ in range(num_blocks)
        ])

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (B, C, T) -> flatten to (B, C*T)
        b = x.shape[0]
        x_flat = x.reshape(b, -1)
        h = self.input_proj(x_flat)
        for block in self.blocks:
            h = F.gelu(h + block(h))
        out = self.head(h)
        return F.relu(out)


class PhysicsInformedThermalNet(nn.Module):
    """
    Hybrid Physics-Informed Neural Network (PINN) for Building Heat Transfer.
    Combines First-Principles thermodynamic transmission & infiltration with deep neural residuals.
    """
    def __init__(self, num_features: int, window_size: int, hidden_dim: int = 64, forecast_horizon: int = 24):
        super().__init__()
        in_dim = num_features * window_size
        
        # Trainable physical transmission and infiltration conductivity parameters
        self.raw_u_trans = nn.Parameter(torch.tensor(0.6))
        self.raw_u_inf = nn.Parameter(torch.tensor(0.04))
        self.raw_u_solar = nn.Parameter(torch.tensor(0.002))

        # Deep residual compensator
        self.neural_residual = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x_flat = x.reshape(b, -1)
        
        # Physics approximation on last known step (channel 0: outdoor temp, channel 2: wind, channel 7: solar)
        t_out = x[:, 0, -1]
        delta_t = torch.clamp(19.0 - t_out, min=0.0)
        wind = torch.clamp(x[:, 2, -1], min=0.0)

        u_trans = F.softplus(self.raw_u_trans)
        u_inf = F.softplus(self.raw_u_inf)

        q_physics_1step = (u_trans * delta_t + u_inf * wind * delta_t).unsqueeze(1)
        # Broadcast physics baseline across 24h horizon
        q_physics = q_physics_1step.repeat(1, 24)

        # Non-linear neural correction
        q_residual = self.neural_residual(x_flat)
        return F.relu(q_physics + q_residual)
