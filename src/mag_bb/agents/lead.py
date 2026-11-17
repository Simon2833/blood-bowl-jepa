"""Raz na turę wolny kolega wychodzi przed nosiciela.

Scripted rusza łapiącego dopiero, gdy ten już dosięga strefy. Tu, przy naszej
piłce, jeden niekryty zawodnik idzie pewnym krokiem na puste pole co najmniej
dwa pola bliżej strefy niż nosiciel. Potem turę dostaje scripted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402


class LeadBot(ScriptedBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.lead_stats = {"taken": 0, "plans": 0}
        self._led = None

    def _make_plan(self, game, ball_carrier):
        self.lead_stats["plans"] += 1
        if self._lead(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _lead(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
        ):
            return False
        key = (int(game.state.half), int(self.my_team.state.turn))
        if self._led == key:
            return False
        try:
            td_path = pf.get_safest_path_to_endzone(game, carrier, allow_team_reroll=True)
        except Exception:
            td_path = None
        if td_path is not None and float(td_path.prob) >= 0.7:
            return False
        here = int(game.get_distance_to_endzone(carrier))
        best = None
        best_gain = 1
        for player in self.my_team.players:
            if (
                player is carrier
                or player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
            ):
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, player)
            except Exception:
                continue
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < 1:
                    continue
                dest = path.get_last_step()
                if dest is None or game.get_player_at(dest) not in (None, player):
                    continue
                if game.num_tackle_zones_at(player, dest) > 0:
                    continue
                gain = here - int(abs(dest.x - game.get_opp_endzone_x(self.my_team)))
                if gain < 2 or gain <= best_gain:
                    continue
                best_gain = gain
                best = (player, path, start)
        if best is None:
            return False
        player, path, start = best
        self.actions = [start, *path_to_move_actions(game, player, path, do_assertions=False)]
        self._led = key
        self.lead_stats["taken"] += 1
        return True
