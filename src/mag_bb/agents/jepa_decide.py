"""JEPA wartości tury wybiera akcję przy każdym planie.

Kandydaci są z silnika: punkt, podanie, bieg, odbiór, blitz, blok, dojście.
Głowa z runs/jepa/drive_value/margin.pt dostaje planszę po tej akcji
i bierze ją tylko, gdy wartość jest wyższa niż zostanie w miejscu.
Bez kopii stanu. Pin tour się nie zmienia.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl
import numpy as np
import torch
from botbowl import Action, ActionType
from botbowl.ai.env import BotBowlEnv
from torch import nn

from mag_bb.agents.prob_ev import ProbEvBot, _Cand
from mag_bb.competition import competition_conf
from mag_bb.jepa.obs import observation_from_game

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "runs" / "jepa" / "drive_value" / "margin.pt"
SCORE_I = 16


class DriveValueNet(nn.Module):
    def __init__(self, channels: int, ball_i: int):
        super().__init__()
        self.ball_i = ball_i
        self.trunk = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(16 + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, spatial: torch.Tensor, margin: torch.Tensor) -> torch.Tensor:
        hidden = self.trunk(spatial)
        pooled = hidden.mean(dim=(2, 3))
        ball = spatial[:, self.ball_i]
        weight = ball.flatten(1)
        width = spatial.shape[-1]
        cols = torch.linspace(0, 1, width, device=spatial.device, dtype=spatial.dtype)
        cols = cols.view(1, 1, width).expand(spatial.shape[0], spatial.shape[2], width)
        mass = weight.sum(dim=1).clamp_min(1e-6)
        ball_x = (weight.view(spatial.shape[0], -1, width) * cols).sum(dim=(1, 2)) / mass
        return self.fc(torch.cat([pooled, ball_x.unsqueeze(1), margin.unsqueeze(1)], dim=1)).squeeze(1)


def _load_net() -> DriveValueNet:
    if not CKPT.is_file():
        raise FileNotFoundError(CKPT)
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    net = DriveValueNet(int(blob["channels"]), int(blob["ball_i"]))
    net.load_state_dict(blob["net"])
    net.eval()
    return net


class JepaDecideBot(ProbEvBot):
    BOT_ID = "jepa-decide"
    MODE = "all"

    def __init__(self, name: str):
        super().__init__(name)
        self.mode = type(self).MODE
        self._net = _load_net()
        self._env = BotBowlEnv(env_conf=competition_conf())
        self.ball_stats = {
            "plans": 0,
            "stand": 0,
            "scripted": 0,
            "end": 0,
            "score": 0,
            "pass": 0,
            "move": 0,
            "blitz": 0,
            "block": 0,
            "open": 0,
        }

    @staticmethod
    def register_bot() -> None:
        names = [b.lower() for b in botbowl.list_bots()]
        if JepaDecideBot.BOT_ID.lower() not in names:
            botbowl.register_bot(JepaDecideBot.BOT_ID, JepaDecideBot)

    def _make_plan(self, game, ball_carrier):
        self.ball_stats["plans"] += 1
        if self._stand_up(game):
            return
        if self.mode == "end":
            ScriptedBot._make_plan(self, game, ball_carrier)
            if self.actions and self.actions[0].action_type != ActionType.END_TURN:
                self.ball_stats["scripted"] += 1
                return
            self._jepa_plan(game, ball_carrier, balls_only=True)
            return
        self._jepa_plan(game, ball_carrier)

    def _stand_up(self, game) -> bool:
        for player in self.my_team.players:
            if player.position is None or player.state.up or player.state.stunned or player.state.used:
                continue
            if game.num_tackle_zones_in(player) <= 0:
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            self.actions = [start, Action(ActionType.STAND_UP)]
            self.ball_stats["stand"] += 1
            return True
        return False

    def _jepa_plan(self, game, ball_carrier, *, balls_only: bool = False) -> None:
        base = self._board_value(game)
        cands: list[_Cand] = []
        cands.extend(self._score_cands(game, ball_carrier))
        cands.extend(self._pass_cands(game, ball_carrier))
        cands.extend(self._move_cands(game, ball_carrier))
        cands.extend(self._pickup_cands(game))
        cands.extend(self._blitz_cands(game, ball_carrier))
        if not balls_only:
            cands.extend(self._block_cands(game))
            cands.extend(self._open_cands(game, ball_carrier))
        best_v = None
        best = None
        if base is not None:
            for cand in cands:
                value = self._value_of(game, cand)
                if value is None:
                    continue
                if best_v is None or value > best_v:
                    best_v = value
                    best = cand
        if best is None or best_v is None or base is None or best_v <= base:
            self.actions = [Action(ActionType.END_TURN)]
            self.ball_stats["end"] += 1
            return
        self.actions = list(best.actions)
        kind = best.kind if best.kind in self.ball_stats else "move"
        self.ball_stats[kind] += 1

    def _board_value(self, game) -> float | None:
        obs = observation_from_game(self._env, game)
        if obs is None:
            return None
        return self._value_spatial(obs[0], obs[1])

    def _value_spatial(self, spatial: np.ndarray, non_spatial: np.ndarray) -> float:
        board = torch.from_numpy(np.ascontiguousarray(spatial)).unsqueeze(0)
        margin = torch.tensor([float(non_spatial[SCORE_I])], dtype=board.dtype)
        with torch.no_grad():
            return float(self._net(board, margin))

    def _value_of(self, game, cand: _Cand) -> float | None:
        player = next((a.player for a in cand.actions if a.player is not None), None)
        move_dest = None
        terminal = None
        for action in cand.actions:
            if action.action_type == ActionType.MOVE and action.position is not None:
                move_dest = action.position
            elif action.action_type in (
                ActionType.BLOCK,
                ActionType.PASS,
                ActionType.HANDOFF,
                ActionType.FOUL,
            ):
                terminal = action
                break
        if terminal is not None and terminal.action_type == ActionType.PASS:
            return self._with_ball_at(game, terminal.position)
        if terminal is not None and terminal.action_type == ActionType.BLOCK:
            if move_dest is None or player is None:
                return None
            return self._with_player_at(game, player, move_dest)
        if move_dest is not None and player is not None:
            return self._with_player_at(game, player, move_dest)
        return None

    def _with_player_at(self, game, player, dest) -> float | None:
        if dest is None or player.position is None:
            return None
        if game.get_player_at(dest) not in (None, player):
            return None
        origin = game.get_square(player.position.x, player.position.y)
        try:
            game.move(player, dest)
            return self._board_value(game)
        finally:
            if player.position != origin:
                game.move(player, origin)

    def _with_ball_at(self, game, dest) -> float | None:
        ball_pos = game.get_ball_position()
        if ball_pos is None or dest is None:
            return None
        ball = game.get_ball_at(ball_pos)
        if ball is None:
            return None
        origin = game.get_square(ball_pos.x, ball_pos.y)
        carried = ball.is_carried
        try:
            game.move(ball, dest)
            return self._board_value(game)
        finally:
            if ball.position != origin:
                game.move(ball, origin)
            ball.is_carried = carried
