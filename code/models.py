"""Model zoo: direct multi-horizon forecasters sharing a common interface."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Flattened lookback window -> MLP -> all horizons."""

    def __init__(self, lookback: int, n_feat: int, n_out: int, hidden: int = 256,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(lookback * n_feat, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_out),
        )

    def forward(self, x):
        return self.net(x)


class LSTMForecaster(nn.Module):
    """2-layer LSTM; the final hidden state predicts every horizon."""

    def __init__(self, n_feat: int, n_out: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class CausalBlock(nn.Module):
    """Residual dilated causal convolution block (TCN-style)."""

    def __init__(self, channels: int, dilation: int, kernel: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.norm = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x):
        y = nn.functional.pad(x, (self.pad, 0))
        y = self.conv(y)
        y = self.norm(y)
        y = self.act(y)
        y = self.drop(y)
        return x + y


class TCNForecaster(nn.Module):
    """Stacked residual TCN; the last timestep feeds the output head."""

    def __init__(self, n_feat: int, n_out: int, channels: int = 64, kernel: int = 3,
                 dilations=(1, 2, 4, 8, 16), dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_feat, channels, 1)
        self.blocks = nn.Sequential(
            *[CausalBlock(channels, d, kernel, dropout) for d in dilations]
        )
        self.head = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, n_out))

    def forward(self, x):
        # (B, T, F) -> (B, F, T)
        h = self.inp(x.transpose(1, 2))
        h = self.blocks(h)
        return self.head(h[:, :, -1])


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
