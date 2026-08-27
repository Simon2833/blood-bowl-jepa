"""Encoder stanu: CNN(spatial) + MLP(non_spatial) -> latent."""
from __future__ import annotations

import torch
from torch import nn


class StateEncoder(nn.Module):
    """Mapuje obserwację botbowl na wektor latent (domyślnie 256-d)."""

    def __init__(
        self,
        *,
        spatial_channels: int = 44,
        spatial_hw: tuple[int, int] = (17, 28),
        non_spatial_dim: int = 115,
        latent_dim: int = 256,
        cnn_channels: tuple[int, ...] = (64, 128, 128),
    ):
        super().__init__()
        self.spatial_channels = spatial_channels
        self.spatial_hw = spatial_hw
        self.non_spatial_dim = non_spatial_dim
        self.latent_dim = latent_dim

        layers: list[nn.Module] = []
        in_ch = spatial_channels
        for i, out_ch in enumerate(cnn_channels):
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            layers.append(nn.GELU())
            if i > 0:
                layers.append(nn.MaxPool2d(2))
            in_ch = out_ch
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.spatial_cnn = nn.Sequential(*layers)

        mlp_hidden = max(latent_dim, 256)
        self.non_spatial_mlp = nn.Sequential(
            nn.Linear(non_spatial_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.GELU(),
        )

        self.proj = nn.Sequential(
            nn.Linear(cnn_channels[-1] + mlp_hidden, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, spatial: torch.Tensor, non_spatial: torch.Tensor) -> torch.Tensor:
        if spatial.dim() == 3:
            spatial = spatial.unsqueeze(0)
        if non_spatial.dim() == 1:
            non_spatial = non_spatial.unsqueeze(0)

        spatial_feat = self.spatial_cnn(spatial).flatten(1)
        non_spatial_feat = self.non_spatial_mlp(non_spatial)
        return self.proj(torch.cat([spatial_feat, non_spatial_feat], dim=1))
