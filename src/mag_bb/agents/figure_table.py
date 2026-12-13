"""Tabela 22 figur i krawędzie sąsiedztwa. Enkoder v1 tu nie wchodzi."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

FIG_DIM = 10
EDGE_DIM = 3
MAX_FIG = 22
MAX_EDGE = 48
SKILLS = ("block", "dodge", "sure hands", "catch", "pass")


class KeepHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fig = nn.Linear(FIG_DIM, 32)
        self.edge = nn.Linear(EDGE_DIM, 32)
        self.out = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(
        self,
        fig: torch.Tensor,
        edge: torch.Tensor,
        fig_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_fig = self.fig(fig) * fig_mask.unsqueeze(-1)
        hidden_edge = self.edge(edge) * edge_mask.unsqueeze(-1)
        n_fig = fig_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        n_edge = edge_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        pooled = torch.cat([hidden_fig.sum(dim=1) / n_fig, hidden_edge.sum(dim=1) / n_edge], dim=1)
        return self.out(pooled).squeeze(-1)


def _pack(rows: list[dict], width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ordered = sorted(rows, key=lambda row: (-row["own"], row["y"], row["x"]))[:MAX_FIG]
    fig = np.zeros((MAX_FIG, FIG_DIM), dtype=np.float32)
    fig_mask = np.zeros(MAX_FIG, dtype=np.float32)
    denom_x = max(1, width - 1)
    denom_y = max(1, height - 1)
    for i, row in enumerate(ordered):
        fig_mask[i] = 1.0
        skills = row["skills"]
        fig[i] = (
            row["own"],
            row["x"] / denom_x,
            row["y"] / denom_y,
            row["up"],
            row["has_ball"],
            skills[0],
            skills[1],
            skills[2],
            skills[3],
            skills[4],
        )
    ball_side = 0.0
    if any(row["own"] == 1.0 and row["has_ball"] == 1.0 for row in ordered):
        ball_side = 1.0
    elif any(row["own"] == 0.0 and row["has_ball"] == 1.0 for row in ordered):
        ball_side = -1.0
    edges = []
    for i, left in enumerate(ordered):
        for right in ordered[i + 1 :]:
            dist = max(abs(left["x"] - right["x"]), abs(left["y"] - right["y"]))
            if dist != 1:
                continue
            zone = 1.0 if left["own"] != right["own"] else 0.0
            edges.append((0 if zone else 1, dist / 8.0, ball_side, zone))
    edges.sort()
    edge = np.zeros((MAX_EDGE, EDGE_DIM), dtype=np.float32)
    edge_mask = np.zeros(MAX_EDGE, dtype=np.float32)
    for i, item in enumerate(edges[:MAX_EDGE]):
        edge_mask[i] = 1.0
        edge[i] = item[1:]
    return fig, edge, fig_mask, edge_mask


def rows_from_spatial(spatial: np.ndarray, ids: dict[str, int]) -> tuple[list[dict], int, int]:
    height, width = spatial.shape[1], spatial.shape[2]
    ball = spatial[ids["balls"]] > 0.5
    own = spatial[ids["own players"]] > 0.5
    opp = spatial[ids["opp players"]] > 0.5
    up = spatial[ids["standing players"]] > 0.5
    skill_planes = [spatial[ids[name]] > 0.5 for name in SKILLS]
    rows = []
    ys, xs = np.where(own | opp)
    for y, x in zip(ys.tolist(), xs.tolist()):
        rows.append(
            {
                "own": 1.0 if own[y, x] else 0.0,
                "x": int(x),
                "y": int(y),
                "up": 1.0 if up[y, x] else 0.0,
                "has_ball": 1.0 if ball[y, x] else 0.0,
                "skills": [1.0 if plane[y, x] else 0.0 for plane in skill_planes],
            }
        )
    return rows, width, height


def rows_from_game(game, team) -> tuple[list[dict], int, int]:
    from botbowl.core.table import Skill

    width, height = int(game.arena.width), int(game.arena.height)
    carrier = game.get_ball_carrier()
    skill_list = (Skill.BLOCK, Skill.DODGE, Skill.SURE_HANDS, Skill.CATCH, Skill.PASS)
    rows = []
    for side_team, own in ((team, 1.0), (game.get_opp_team(team), 0.0)):
        for player in side_team.players:
            if player.position is None:
                continue
            rows.append(
                {
                    "own": own,
                    "x": int(player.position.x),
                    "y": int(player.position.y),
                    "up": 1.0 if player.state.up else 0.0,
                    "has_ball": 1.0 if player is carrier else 0.0,
                    "skills": [1.0 if player.has_skill(skill) else 0.0 for skill in skill_list],
                }
            )
    return rows, width, height


def pack_game(game, team) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, width, height = rows_from_game(game, team)
    fig, edge, fig_mask, edge_mask = _pack(rows, width, height)
    return (
        torch.from_numpy(fig).unsqueeze(0),
        torch.from_numpy(edge).unsqueeze(0),
        torch.from_numpy(fig_mask).unsqueeze(0),
        torch.from_numpy(edge_mask).unsqueeze(0),
    )


def pack_spatial(spatial: np.ndarray, ids: dict[str, int]):
    rows, width, height = rows_from_spatial(spatial, ids)
    return _pack(rows, width, height)


def move_player(rows: list[dict], *, own: float, x: int, y: int, nx: int, ny: int) -> list[dict]:
    out = [dict(row) for row in rows]
    for row in out:
        if row["own"] == own and row["x"] == x and row["y"] == y:
            row["x"] = int(nx)
            row["y"] = int(ny)
            break
    return out
