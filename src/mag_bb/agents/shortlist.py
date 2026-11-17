"""Cztery akcje z silnika. Głowa rank.pt wybiera jedną. Plan scripted nie jest wołany.

Punkt od szansy 0.7, podanie do bliższego kolegi, pewny krok z piłką,
blitz ich nosiciela. Wchodzi akcja z największą przewagą nad zostaniem.
Gdy żadna nie wygrywa, tura się kończy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl.core.pathfinding as pf
import torch
from botbowl import Action, ActionType, Skill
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


class ShortlistBot(ScriptedBot):
    def __init__(self, name: str, mode: str = "head"):
        super().__init__(name)
        self.mode = mode
        self.env = BotBowlEnv(env_conf=competition_conf())
        self.model = None
        self.head = None
        if mode == "head" or mode.startswith("head-"):
            self.model, _ = load_jepa_checkpoint(_V1)
            self.model.eval()
            blob = torch.load(_HEAD, map_location="cpu", weights_only=False)
            weight = blob["net"]["net.0.weight"]
            self.head = _Head(int(weight.shape[1]))
            self.head.load_state_dict(blob["net"])
            self.head.eval()
        self.list_stats = {
            "plans": 0,
            "checked": 0,
            "taken": 0,
            "ended": 0,
            "score": 0,
            "handoff": 0,
            "step": 0,
            "blitz": 0,
        }

    def _make_plan(self, game, ball_carrier):
        self.list_stats["plans"] += 1
        candidates = list(self._candidates(game, ball_carrier))
        picked = self._pick(game, candidates)
        if picked is None:
            self.list_stats["ended"] += 1
            self.actions = [Action(ActionType.END_TURN)]
            return
        kind, actions = picked
        self.actions = actions
        self.list_stats["taken"] += 1
        self.list_stats[kind] += 1

    def _pick(self, game, candidates):
        mode = self.mode
        if mode == "menu":
            if not candidates:
                return None
            kind, actions, _picture = candidates[0]
            return kind, actions
        if mode in ("score", "handoff", "step", "blitz"):
            for kind, actions, _picture in candidates:
                if kind == mode:
                    return kind, actions
            return None
        if mode.startswith("head-"):
            want = mode.split("-", 1)[1]
            candidates = [row for row in candidates if row[0] == want]
        best_kind = None
        best_actions = None
        best_margin = 0.0
        for kind, actions, picture in candidates:
            margin = self._margin(game, picture)
            if margin is None:
                continue
            self.list_stats["checked"] += 1
            if margin <= best_margin:
                continue
            best_margin = margin
            best_kind = kind
            best_actions = actions
        if best_actions is None:
            return None
        return best_kind, best_actions

    def _candidates(self, game, carrier):
        found = []
        score = self._score_path(game, carrier)
        if score is not None:
            found.append(score)
        handoff = self._handoff(game, carrier)
        if handoff is not None:
            found.append(handoff)
        step = self._sure_step(game, carrier)
        if step is not None:
            found.append(step)
        blitz = self._blitz(game, carrier)
        if blitz is not None:
            found.append(blitz)
        return found

    def _score_path(self, game, carrier):
        if not self._our_ball(carrier) or carrier.state.used or not carrier.state.up:
            return None
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            return None
        try:
            path = pf.get_safest_path_to_endzone(game, carrier, allow_team_reroll=True)
        except Exception:
            return None
        if path is None or len(path.steps) < 2 or float(path.prob) < 0.7:
            return None
        dest = path.get_last_step()
        if dest is None:
            return None
        actions = [start, *path_to_move_actions(game, carrier, path, do_assertions=False)]
        return "score", actions, ("move", carrier, dest)

    def _handoff(self, game, carrier):
        if not self._our_ball(carrier) or carrier.state.used or not game.is_handoff_available():
            return None
        start = Action(ActionType.START_HANDOFF, player=carrier)
        if not game._is_action_allowed(start):
            return None
        here = int(game.get_distance_to_endzone(carrier))
        best = None
        best_gain = 0
        for player in self.my_team.players:
            if (
                player is carrier
                or player.position is None
                or player.state.used
                or not player.state.up
            ):
                continue
            gain = here - int(game.get_distance_to_endzone(player))
            if gain < 1 or gain <= best_gain:
                continue
            try:
                path = pf.get_safest_path(game, carrier, player.position, allow_team_reroll=True)
            except Exception:
                continue
            if path is None or len(path.steps) < 2:
                continue
            best_gain = gain
            best = (player, path)
        if best is None:
            return None
        player, path = best
        actions = [start, *path_to_move_actions(game, carrier, path, do_assertions=False)]
        return "handoff", actions, ("ball", player.position)

    def _sure_step(self, game, carrier):
        if not self._our_ball(carrier) or carrier.state.used or not carrier.state.up:
            return None
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            return None
        end_x = int(game.get_opp_endzone_x(self.my_team))
        here = abs(int(carrier.position.x) - end_x)
        best = None
        best_gain = 0
        try:
            paths = pf.get_all_paths(game, carrier, allow_team_reroll=True)
        except Exception:
            return None
        for path in paths:
            if path is None or len(path.steps) < 2 or float(path.prob) < 1:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            if game.num_tackle_zones_at(carrier, dest) > 0:
                continue
            gain = here - abs(int(dest.x) - end_x)
            if gain < 1 or gain <= best_gain:
                continue
            best_gain = gain
            best = path
        if best is None:
            return None
        dest = best.get_last_step()
        actions = [start, *path_to_move_actions(game, carrier, best, do_assertions=False)]
        return "step", actions, ("move", carrier, dest)

    def _blitz(self, game, carrier):
        if (
            carrier is None
            or carrier.team == self.my_team
            or carrier.position is None
            or not carrier.state.up
            or not game.is_blitz_available()
        ):
            return None
        best = None
        best_prob = 0.5
        for blitzer in self.my_team.players:
            if (
                blitzer.position is None
                or blitzer.state.used
                or not blitzer.state.up
                or game.num_tackle_zones_in(blitzer) > 0
                or not blitzer.has_skill(Skill.BLOCK)
            ):
                continue
            start = Action(ActionType.START_BLITZ, player=blitzer)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, blitzer, blitz=True)
            except Exception:
                continue
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < best_prob:
                    continue
                if game.get_player_at(path.get_last_step()) is not carrier:
                    continue
                best_prob = float(path.prob)
                best = (blitzer, path, start)
        if best is None:
            return None
        blitzer, path, start = best
        actions = [start, *path_to_move_actions(game, blitzer, path, do_assertions=False)]
        return "blitz", actions, ("down", carrier)

    def _our_ball(self, carrier) -> bool:
        return (
            carrier is not None
            and carrier.team == self.my_team
            and carrier.position is not None
        )

    @torch.no_grad()
    def _margin(self, game, picture) -> float | None:
        now = observation_from_game(self.env, game)
        if now is None:
            return None
        kind = picture[0]
        after = None
        if kind == "move":
            player, dest = picture[1], picture[2]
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
        elif kind == "ball":
            dest = picture[1]
            ball_pos = game.get_ball_position()
            ball = game.get_ball_at(ball_pos) if ball_pos is not None else None
            if ball is None or ball_pos is None:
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
        else:
            player = picture[1]
            was_up = bool(player.state.up)
            ball = game.get_ball_at(player.position) if game.has_ball(player) else None
            carried = bool(ball.is_carried) if ball is not None else False
            try:
                player.state.up = False
                if ball is not None:
                    ball.is_carried = False
                after = observation_from_game(self.env, game)
            finally:
                player.state.up = was_up
                if ball is not None:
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
