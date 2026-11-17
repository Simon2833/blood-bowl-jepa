"""JEPA na pełnej planszy 17×28. Bez AdaptiveAvgPool.

Pula 1×1 w v1 wyrzuca kolumnę piłki. Tu konwolucje zostają na każdym polu,
a głowa czyta kolumnę z mapy, nie z wektora po uśrednieniu.
CHECKPOINT_SCRIPTED (pin v1) ten moduł nie nadpisuje.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class SpatialEncoder(nn.Module):
    def __init__(self, spatial_channels: int = 46, non_spatial_dim: int = 115, width: int = 32):
        super().__init__()
        self.spatial_channels = spatial_channels
        self.width = width
        self.cnn = nn.Sequential(
            nn.Conv2d(spatial_channels, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.side = nn.Sequential(
            nn.Linear(non_spatial_dim, width),
            nn.GELU(),
        )

    def forward(self, spatial: torch.Tensor, non_spatial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if spatial.dim() == 3:
            spatial = spatial.unsqueeze(0)
        if non_spatial.dim() == 1:
            non_spatial = non_spatial.unsqueeze(0)
        local = self.cnn(_with_coords(spatial))
        side = self.side(non_spatial).unsqueeze(-1).unsqueeze(-1)
        return local + side, local


class SpatialJEPA(nn.Module):
    def __init__(self, *, spatial_channels: int = 44, non_spatial_dim: int = 115, width: int = 32):
        super().__init__()
        self.spatial_channels = spatial_channels
        self.width = width
        enc_kw = dict(
            spatial_channels=spatial_channels + 2,
            non_spatial_dim=non_spatial_dim,
            width=width,
        )
        self.context_encoder = SpatialEncoder(**enc_kw)
        self.target_encoder = SpatialEncoder(**enc_kw)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
        )
        self.ball_head = nn.Conv2d(width, 1, kernel_size=1)

    def encode_context(self, spatial: torch.Tensor, non_spatial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.context_encoder(spatial, non_spatial)

    @torch.no_grad()
    def encode_target(self, spatial: torch.Tensor, non_spatial: torch.Tensor) -> torch.Tensor:
        full, _local = self.target_encoder(spatial, non_spatial)
        return full

    def predict(self, full: torch.Tensor) -> torch.Tensor:
        return self.predictor(full)

    def column_from(self, feat: torch.Tensor) -> torch.Tensor:
        logits = self.ball_head(feat).squeeze(1)
        col = logits.sum(dim=1)
        weight = torch.softmax(col, dim=-1)
        xs = torch.arange(col.shape[-1], device=col.device, dtype=col.dtype)
        return (weight * xs).sum(dim=-1)

    def ball_now(self, spatial: torch.Tensor, non_spatial: torch.Tensor) -> torch.Tensor:
        _full, local = self.encode_context(spatial, non_spatial)
        return self.column_from(local)

    def ball_future(self, spatial: torch.Tensor, non_spatial: torch.Tensor) -> torch.Tensor:
        """Kolumna z predykcji samej mapy planszy. Wektor non_spatial ma kolumnę piłki i nie wchodzi tu."""
        _full, local = self.encode_context(spatial, non_spatial)
        return self.column_from(self.predict(local))

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.996) -> None:
        for p_tgt, p_ctx in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)


def _with_coords(spatial: torch.Tensor) -> torch.Tensor:
    b, _, h, w = spatial.shape
    xs = torch.linspace(0, 1, w, device=spatial.device, dtype=spatial.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    ys = torch.linspace(0, 1, h, device=spatial.device, dtype=spatial.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    return torch.cat([spatial, xs, ys], dim=1)


def ball_columns(spatial: torch.Tensor, ball_i: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Środek masy kanału piłki i maska klatek, na których piłka jest."""
    plane = spatial[:, ball_i].float()
    mass = plane.sum(dim=(1, 2))
    xs = torch.arange(plane.shape[-1], device=plane.device, dtype=plane.dtype)
    col = (plane.sum(dim=1) * xs).sum(dim=-1) / mass.clamp_min(1e-6)
    return col, mass > 0.5


def shift_ball(spatial: torch.Tensor, ball_i: int, dx: int) -> torch.Tensor:
    out = spatial.clone()
    plane = out[:, ball_i]
    moved = torch.zeros_like(plane)
    if dx > 0:
        moved[:, :, dx:] = plane[:, :, :-dx]
    elif dx < 0:
        moved[:, :, :dx] = plane[:, :, -dx:]
    else:
        moved = plane
    out[:, ball_i] = moved
    return out


def load_spatial(path: Path | str, device: torch.device | str = "cpu") -> tuple[SpatialJEPA, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not ckpt.get("spatial"):
        raise ValueError(f"To nie jest checkpoint spatial JEPA: {path}")
    model = SpatialJEPA(width=int(ckpt.get("width", 32)))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, ckpt
