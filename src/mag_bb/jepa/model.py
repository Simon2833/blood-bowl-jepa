"""Minimalny I-JEPA: context encoder, target encoder (EMA), predictor."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from mag_bb.jepa.encoder import StateEncoder


class LatentPredictor(nn.Module):
    def __init__(self, latent_dim: int = 256, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or latent_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class JEPAModel(nn.Module):
    """Context encoder + EMA target encoder + predictor w latent."""

    def __init__(
        self,
        *,
        spatial_channels: int = 44,
        spatial_hw: tuple[int, int] = (17, 28),
        non_spatial_dim: int = 115,
        latent_dim: int = 256,
    ):
        super().__init__()
        enc_kw = dict(
            spatial_channels=spatial_channels,
            spatial_hw=spatial_hw,
            non_spatial_dim=non_spatial_dim,
            latent_dim=latent_dim,
        )
        self.context_encoder = StateEncoder(**enc_kw)
        self.target_encoder = deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = LatentPredictor(latent_dim)

    def encode_context(
        self, spatial: torch.Tensor, non_spatial: torch.Tensor
    ) -> torch.Tensor:
        return self.context_encoder(spatial, non_spatial)

    @torch.no_grad()
    def encode_target(
        self, spatial: torch.Tensor, non_spatial: torch.Tensor
    ) -> torch.Tensor:
        return self.target_encoder(spatial, non_spatial)

    def predict(self, z_context: torch.Tensor) -> torch.Tensor:
        return self.predictor(z_context)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.996) -> None:
        for p_tgt, p_ctx in zip(
            self.target_encoder.parameters(),
            self.context_encoder.parameters(),
        ):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def forward(
        self,
        spatial_t: torch.Tensor,
        non_spatial_t: torch.Tensor,
        spatial_tk: torch.Tensor,
        non_spatial_tk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_t = self.encode_context(spatial_t, non_spatial_t)
        z_tk = self.encode_target(spatial_tk, non_spatial_tk)
        pred_z = self.predict(z_t)
        return pred_z, z_tk
