"""Faul leżącego obok ich nosiciela.

Scripted faula nie ma. Tu, gdy piłka jest u nich i faul w tej turze jest wolny,
wolny zawodnik dochodzi z szansą co najmniej 0.75 do leżącego, który stoi
przy ich nosicielu, a rzut pancerza jest co najwyżej 8.
"""
from __future__ import annotations

import sys
from pathlib import Path

from botbowl import Action, ActionType
from botbowl.core.pathfinding.python_pathfinding import Pathfinder

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402


class FoulMarkBot(ScriptedBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.foul_stats = {"taken": 0, "plans": 0}

    def _make_plan(self, game, ball_carrier):
        self.foul_stats["plans"] += 1
        if self._foul(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _foul(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team == self.my_team
            or carrier.position is None
            or not carrier.state.up
            or not game.is_foul_available()
        ):
            return False
        best = None
        best_key = None
        for player in self.my_team.players:
            if (
                player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
            ):
                continue
            start = Action(ActionType.START_FOUL, player=player)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = Pathfinder(game, player, can_foul=True).get_paths()
            except Exception:
                continue
            for path in paths:
                if path is None or path.foul_roll is None or int(path.foul_roll) > 8:
                    continue
                if float(path.prob) < 0.75:
                    continue
                dest = path.get_last_step()
                target = game.get_player_at(dest)
                if (
                    target is None
                    or target.team == self.my_team
                    or target.state.up
                    or target.position is None
                    or target.position.distance(carrier.position) != 1
                ):
                    continue
                key = (-int(path.foul_roll), float(path.prob))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (player, path, start)
        if best is None:
            return False
        player, path, start = best
        self.actions = [start, *path_to_move_actions(game, player, path, do_assertions=False)]
        self.foul_stats["taken"] += 1
        return True
