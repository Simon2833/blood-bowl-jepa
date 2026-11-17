"""Podanie z relay, ale odbiorcę wybiera głowa rank.pt.

Kandydat: kolega co najmniej dwa pola bliżej, ścieżka i chwyt od 0.5.
Podanie wchodzi tylko wtedy, gdy głowa stawia planszę z piłką na jego polu
wyżej niż stanie. Wybór to największa przewaga.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl.core.pathfinding as pf
import torch
from botbowl import Action, ActionType
from botbowl.ai.env import BotBowlEnv
from torch import nn

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402

from mag_bb.agents.relay import RelayBot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.jepa.ball_head import pre_pool_map  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.obs import observation_from_game  # noqa: E402

_HEAD = Path(__file__).resolve().parents[3] / "runs" / "jepa" / "action_cond" / "rank.pt"
_V1 = Path(__file__).resolve().parents[3] / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"


class _Head(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class RelayRankBot(RelayBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.env = BotBowlEnv(env_conf=competition_conf())
        self.model, _ = load_jepa_checkpoint(_V1)
        self.model.eval()
        blob = torch.load(_HEAD, map_location="cpu", weights_only=False)
        weight = blob["net"]["net.0.weight"]
        self.head = _Head(int(weight.shape[1]))
        self.head.load_state_dict(blob["net"])
        self.head.eval()
        self.rank_stats = {"checked": 0, "taken": 0, "rejected": 0}

    def _make_plan(self, game, ball_carrier):
        self.relay_stats["plans"] += 1
        if self._rank_relay(game, ball_carrier):
            return
        ScriptedBot._make_plan(self, game, ball_carrier)

    def _rank_relay(self, game, carrier) -> bool:
        if not self._ready(game, carrier):
            return False
        here = int(game.get_distance_to_endzone(carrier))
        best = None
        best_margin = 0.0
        saw = False
        for player in self.my_team.players:
            if (
                player is carrier
                or player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
            ):
                continue
            gain = here - int(game.get_distance_to_endzone(player))
            if gain < 2:
                continue
            try:
                path = pf.get_safest_path(game, carrier, player.position, allow_team_reroll=True)
                catch = game.get_catch_prob(
                    player, handoff=True, allow_catch_reroll=True, allow_team_reroll=True
                )
            except Exception:
                continue
            if path is None or float(path.prob) < 0.5 or float(catch) < 0.5:
                continue
            margin = self._margin(game, player.position)
            if margin is None:
                continue
            saw = True
            self.rank_stats["checked"] += 1
            if margin <= best_margin:
                continue
            best_margin = margin
            best = path
        if not saw:
            return False
        if best is None:
            self.rank_stats["rejected"] += 1
            return False
        self.actions = [
            Action(ActionType.START_HANDOFF, player=carrier),
            *path_to_move_actions(game, carrier, best, do_assertions=False),
        ]
        self.rank_stats["taken"] += 1
        return True

    @torch.no_grad()
    def _margin(self, game, dest) -> float | None:
        now = observation_from_game(self.env, game)
        ball_pos = game.get_ball_position()
        if now is None or ball_pos is None:
            return None
        ball = game.get_ball_at(ball_pos)
        if ball is None:
            return None
        origin = game.get_square(ball_pos.x, ball_pos.y)
        carried = bool(ball.is_carried)
        try:
            game.move(ball, dest)
            after = observation_from_game(self.env, game)
        finally:
            if ball.position != origin:
                game.move(ball, origin)
            ball.is_carried = carried
        if after is None:
            return None
        return float(self._score(after) - self._score(now))

    def _score(self, obs) -> torch.Tensor:
        spatial = torch.from_numpy(obs[0]).float().unsqueeze(0)
        non_spatial = torch.from_numpy(obs[1]).float().unsqueeze(0)
        dim = self.model.context_encoder.non_spatial_dim
        if non_spatial.shape[-1] != dim:
            non_spatial = non_spatial[..., :dim]
        return self.head(pre_pool_map(self.model.context_encoder, spatial))
