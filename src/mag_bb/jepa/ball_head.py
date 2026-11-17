"""Głowa kolumny piłki na mapie cech przed AdaptiveAvgPool. Enkoder v1 zostaje zamrożony."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from mag_bb.jepa.encoder import StateEncoder


class BallProgressHead(nn.Module):
    def __init__(self, in_dim: int = 3584):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = (feat - self.feat_mean) / self.feat_std.clamp_min(1e-6)
        return self.net(x)


def pre_pool_map(encoder: StateEncoder, spatial: torch.Tensor) -> torch.Tensor:
    feat = spatial
    for module in list(encoder.spatial_cnn.children())[:-1]:
        feat = module(feat)
    return feat.flatten(1)


class CoordBallReadout(nn.Module):
    """Nowa pierwsza konwolucja z kanałami x/y. Reszta enkodera v1 zostaje zamrożona w treningu."""

    def __init__(self, in_channels: int = 46, out_channels: int = 64):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.head = BallProgressHead(3584)

    def forward_from_tail(self, spatial: torch.Tensor, tail: nn.Module) -> torch.Tensor:
        b, _, h, w = spatial.shape
        xs = torch.linspace(0, 1, w, device=spatial.device).view(1, 1, 1, w).expand(b, 1, h, w)
        ys = torch.linspace(0, 1, h, device=spatial.device).view(1, 1, h, 1).expand(b, 1, h, w)
        hidden = self.act(self.stem(torch.cat([spatial, xs, ys], dim=1)))
        feat = hidden
        for module in tail:
            feat = module(feat)
        return self.head(feat.flatten(1))


class ShiftBallNet(nn.Module):
    """Dwie kolumny: gdzie piłka jest i gdzie będzie. Uczone na parach z ruszonym nosicielem."""

    def __init__(self, in_channels: int = 46, width: int = 32):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.now_head = nn.Conv2d(width, 1, kernel_size=1)
        self.fut_head = nn.Conv2d(width, 1, kernel_size=1)

    def _hidden(self, spatial: torch.Tensor) -> torch.Tensor:
        b, _, h, w = spatial.shape
        xs = torch.linspace(0, 1, w, device=spatial.device, dtype=spatial.dtype).view(1, 1, 1, w)
        ys = torch.linspace(0, 1, h, device=spatial.device, dtype=spatial.dtype).view(1, 1, h, 1)
        xs = xs.expand(b, 1, h, w)
        ys = ys.expand(b, 1, h, w)
        return self.trunk(torch.cat([spatial, xs, ys], dim=1))

    @staticmethod
    def _column(hidden: torch.Tensor, head: nn.Module) -> torch.Tensor:
        logits = head(hidden).squeeze(1)
        col = logits.max(dim=1).values
        weight = torch.softmax(col, dim=-1)
        cols = torch.arange(col.shape[-1], device=col.device, dtype=col.dtype)
        return (weight * cols).sum(dim=-1)

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        return self._column(self._hidden(spatial), self.now_head)

    def forward_future(self, spatial: torch.Tensor) -> torch.Tensor:
        return self._column(self._hidden(spatial), self.fut_head)


def stamp_ball_carrier(spatial, ball_i: int, own_i: int, y: int, x: int, ny: int, nx: int):
    """Kopia planszy: piłka i nosiciel na nowym polu, reszta bez zmian."""
    import numpy as np

    out = np.array(spatial, copy=True)
    height, width = out.shape[1], out.shape[2]
    ny = int(max(0, min(height - 1, ny)))
    nx = int(max(0, min(width - 1, nx)))
    out[ball_i] = 0.0
    out[ball_i, ny, nx] = 1.0
    if 0 <= y < height and 0 <= x < width and float(out[own_i, y, x]) > 0.5:
        out[own_i, y, x] = 0.0
        out[own_i, ny, nx] = 1.0
    return out


def load_shift_net(path: Path | str, device: torch.device | str = "cpu") -> ShiftBallNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = ShiftBallNet(int(ckpt.get("in_channels", 46)), int(ckpt.get("width", 32)))
    net.load_state_dict(ckpt["net"])
    net.to(device)
    net.eval()
    return net


def load_ball_head(path: Path | str, device: torch.device | str = "cpu") -> BallProgressHead:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    head = BallProgressHead(int(ckpt["in_dim"]))
    head.load_state_dict(ckpt["head"])
    head.to(device)
    head.eval()
    return head
