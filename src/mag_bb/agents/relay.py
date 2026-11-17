"""Dwa podania ręczne przed planem scripted.

Najpierw podanie do kolegi, który w tej turze dosięga strefy, gdy łączna szansa
jest od 0.4 i poniżej 0.7. Potem podanie do kolegi co najmniej dwa pola bliżej,
przy szansie dojścia i chwytu od 0.5.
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


class RelayBot(ScriptedBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.relay_stats = {"taken": 0, "score": 0, "plans": 0}

    def _make_plan(self, game, ball_carrier):
        self.relay_stats["plans"] += 1
        if self._score_relay(game, ball_carrier):
            return
        if self._relay(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _ready(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or not game.is_handoff_available()
        ):
            return False
        return game._is_action_allowed(Action(ActionType.START_HANDOFF, player=carrier))

    def _score_relay(self, game, carrier) -> bool:
        if not self._ready(game, carrier):
            return False
        best = None
        best_p = 0.4
        for player in self.my_team.players:
            if (
                player is carrier
                or player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
                or game.get_distance_to_endzone(player) > player.num_moves_left()
            ):
                continue
            try:
                td_path = pf.get_safest_path_to_endzone(game, player, allow_team_reroll=True)
                path = pf.get_safest_path(game, carrier, player.position, allow_team_reroll=True)
                catch = game.get_catch_prob(
                    player, handoff=True, allow_catch_reroll=True, allow_team_reroll=True
                )
            except Exception:
                continue
            if td_path is None or path is None:
                continue
            chance = float(td_path.prob) * float(path.prob) * float(catch)
            if chance < best_p or chance >= 0.7:
                continue
            best_p = chance
            best = path
        if best is None:
            return False
        self.actions = [
            Action(ActionType.START_HANDOFF, player=carrier),
            *path_to_move_actions(game, carrier, best, do_assertions=False),
        ]
        self.relay_stats["score"] += 1
        return True

    def _relay(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or not game.is_handoff_available()
        ):
            return False
        start = Action(ActionType.START_HANDOFF, player=carrier)
        if not game._is_action_allowed(start):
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
            gain = here - int(game.get_distance_to_endzone(player))
            if gain < 2 or gain < best_gain:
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
            best = path
            best_gain = gain
        if best is None:
            return False
        self.actions = [start, *path_to_move_actions(game, carrier, best, do_assertions=False)]
        self.relay_stats["taken"] += 1
        return True
