"""Scripted gra. Ścieżkę do strefy poniżej 0.7 bierzemy tylko wtedy, gdy zamrożony JEPA stawia jej ostatnie pole wyżej niż stanie w miejscu."""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl
import botbowl.core.pathfinding as pf
import torch
from botbowl import Action, ActionType
from botbowl.ai.env import BotBowlEnv
from torch import nn

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402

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


class ActionJepaBot(ScriptedBot):
    BOT_ID = "action-jepa"

    def __init__(self, name: str):
        super().__init__(name)
        self.env = BotBowlEnv(env_conf=competition_conf())
        self.model, _ = load_jepa_checkpoint(_V1)
        self.model.eval()
        blob = torch.load(_HEAD, map_location="cpu", weights_only=False)
        weight = blob["net"]["net.0.weight"]
        self.head = _Head(weight.shape[1])
        self.head.load_state_dict(blob["net"])
        self.head.eval()
        self.step_stats = {"checked": 0, "taken": 0, "rejected": 0}

    def _make_plan(self, game, ball_carrier):
        if self._head_score(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _head_score(self, game, ball_carrier) -> bool:
        if ball_carrier is None or ball_carrier.team != self.my_team:
            return False
        if ball_carrier.position is None or not ball_carrier.state.up or ball_carrier.state.used:
            return False
        try:
            path = pf.get_safest_path_to_endzone(game, ball_carrier, allow_team_reroll=True)
        except Exception:
            return False
        if path is None or not path.steps or float(path.prob) <= 0 or float(path.prob) >= 0.7:
            return False
        dest = path.get_last_step()
        if dest is None or dest == ball_carrier.position:
            return False
        self.step_stats["checked"] += 1
        if not self._better(game, ball_carrier, dest):
            self.step_stats["rejected"] += 1
            return False
        start = Action(ActionType.START_MOVE, player=ball_carrier)
        if not game._is_action_allowed(start):
            return False
        self.actions = [start, *path_to_move_actions(game, ball_carrier, path, do_assertions=False)]
        self.step_stats["taken"] += 1
        return True

    @torch.no_grad()
    def _better(self, game, player, dest) -> bool:
        now = observation_from_game(self.env, game)
        if now is None:
            return False
        origin = game.get_square(player.position.x, player.position.y)
        ball = game.get_ball_at(player.position) if game.has_ball(player) else None
        carried = bool(ball.is_carried) if ball is not None else False
        try:
            game.move(player, dest)
            after = observation_from_game(self.env, game)
        finally:
            if player.position != origin:
                game.move(player, origin)
            if ball is not None:
                if ball.position != origin:
                    game.move(ball, origin)
                ball.is_carried = carried
        if after is None:
            return False
        return float(self._score(after)) > float(self._score(now))

    def _score(self, obs) -> torch.Tensor:
        spatial = torch.from_numpy(obs[0]).float().unsqueeze(0)
        non_spatial = torch.from_numpy(obs[1]).float().unsqueeze(0)
        dim = self.model.context_encoder.non_spatial_dim
        if non_spatial.shape[-1] != dim:
            non_spatial = non_spatial[..., :dim]
        feat = pre_pool_map(self.model.context_encoder, spatial)
        return self.head(feat)


def register_bot() -> None:
    names = [b.lower() for b in botbowl.list_bots()]
    if ActionJepaBot.BOT_ID.lower() not in names:
        botbowl.register_bot(ActionJepaBot.BOT_ID, ActionJepaBot)
