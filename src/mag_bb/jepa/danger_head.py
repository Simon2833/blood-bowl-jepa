"""Głowa zagrożenia na zamrożonym enkoderze v1.

Wejście to plansza po przesunięciu ról (proxy, jak scorer formacji).
Wyjście to logit „w ciągu 2–3 tur tracimy piłkę albo rywal zdobywa punkt”.
Wagi wchodzą do bota tylko, gdy holdout przejdzie.
"""
from __future__ import annotations

from pathlib import Path

import torch
from botbowl.ai.env import BotBowlEnv
from torch import nn

from mag_bb.agents.jepa_scorer import _own_player_layer_index, build_formation_proxy_spatial
from mag_bb.competition import competition_conf
from mag_bb.jepa.ball_head import pre_pool_map
from mag_bb.jepa.checkpoint import load_jepa_checkpoint
from mag_bb.jepa.obs import observation_from_game

V1 = Path(__file__).resolve().parents[3] / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"


class DangerHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)


def proxy_observation(env: BotBowlEnv, game, team, assignment: dict):
    """Obserwacja z własnymi graczami dosuniętymi do celów ról o trzy pola."""
    obs = observation_from_game(env, game)
    if obs is None:
        return None
    spatial, non_spatial = obs
    if not assignment:
        return spatial, non_spatial
    layer = _own_player_layer_index(env)
    flip = bool(env.away_team_active())
    moved = build_formation_proxy_spatial(
        spatial,
        game,
        team,
        assignment,
        layer_idx=layer,
        flip=flip,
        steps=3,
    )
    return moved, non_spatial


class DangerScorer:
    def __init__(self, head_path: Path | str, encoder_path: Path | str | None = None):
        self.env = BotBowlEnv(env_conf=competition_conf())
        self.model, _ = load_jepa_checkpoint(encoder_path or V1)
        self.model.eval()
        blob = torch.load(head_path, map_location="cpu", weights_only=False)
        weight = blob["net"]["net.0.weight"]
        self.head = DangerHead(int(weight.shape[1]))
        self.head.load_state_dict(blob["net"])
        self.head.eval()

    @torch.no_grad()
    def score_obs(self, spatial, non_spatial) -> float:
        spatial_t = torch.from_numpy(spatial).float().unsqueeze(0)
        non_spatial_t = torch.from_numpy(non_spatial).float().unsqueeze(0)
        dim = self.model.context_encoder.non_spatial_dim
        if non_spatial_t.shape[-1] != dim:
            non_spatial_t = non_spatial_t[..., :dim]
        feat = pre_pool_map(self.model.context_encoder, spatial_t)
        return float(self.head(feat).reshape(-1)[0])

    def score_roles(self, game, team, assignment: dict) -> float:
        obs = proxy_observation(self.env, game, team, assignment)
        if obs is None:
            return 0.0
        return self.score_obs(*obs)
