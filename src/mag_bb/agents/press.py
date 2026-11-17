"""Ucieczka z krycia na puste pole i dojście do ich wolnego nosiciela.

Scripted idzie do przodu tylko przy szansie 1 i bez strefy. Tu: szansa od 0.75,
pole docelowe bez strefy przeciwnika. Pin tour nietknięty.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl
import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402

MIN_P = 0.75


class PressBot(ScriptedBot):
    BOT_ID = "press"

    def __init__(self, name: str):
        super().__init__(name)
        self.press_stats = {"escape": 0, "mark": 0, "plans": 0}

    def _make_plan(self, game, ball_carrier):
        self.press_stats["plans"] += 1
        if self._escape(game, ball_carrier):
            return
        if self._mark(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _escape(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            return False
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            return False
        end_x = int(game.get_opp_endzone_x(self.my_team))
        here = abs(int(carrier.position.x) - end_x)
        best = None
        best_key = None
        try:
            paths = pf.get_all_paths(game, carrier, allow_team_reroll=True)
        except Exception:
            return False
        for path in paths:
            if path is None or len(path.steps) < 2 or float(path.prob) < MIN_P:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            if game.num_tackle_zones_at(carrier, dest) > 0:
                continue
            gain = here - abs(int(dest.x) - end_x)
            if gain < 1:
                continue
            key = (gain, float(path.prob))
            if best_key is None or key > best_key:
                best_key = key
                best = path
        if best is None:
            return False
        self.actions = [start, *path_to_move_actions(game, carrier, best, do_assertions=False)]
        self.press_stats["escape"] += 1
        return True

    def _mark(self, game, ball_carrier) -> bool:
        carrier = ball_carrier
        if carrier is None or carrier.team == self.my_team or carrier.position is None or not carrier.state.up:
            return False
        if game.num_tackle_zones_in(carrier) > 0:
            return False
        targets = []
        for square in game.get_adjacent_squares(carrier.position, occupied=False):
            targets.append((square.x, square.y))
        if not targets:
            return False
        target_set = set(targets)
        best = None
        best_key = None
        for player in self.my_team.players:
            if player.position is None or not player.state.up or player.state.used:
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, player, allow_team_reroll=True)
            except Exception:
                continue
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < MIN_P:
                    continue
                dest = path.get_last_step()
                if dest is None or (dest.x, dest.y) not in target_set:
                    continue
                key = (float(path.prob), -player.position.distance(carrier.position))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (player, path, start)
        if best is None:
            return False
        player, path, start = best
        self.actions = [start, *path_to_move_actions(game, player, path, do_assertions=False)]
        self.press_stats["mark"] += 1
        return True
