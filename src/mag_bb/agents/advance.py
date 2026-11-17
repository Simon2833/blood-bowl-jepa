"""Gdy nosiciel jest wolny, a scripted nie ma pewnego czystego kroku,
bierzemy bliższe pole od szansy 0.5, także w kryciu.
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


class AdvanceBot(ScriptedBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.advance_stats = {"taken": 0, "plans": 0}

    def _make_plan(self, game, ball_carrier):
        self.advance_stats["plans"] += 1
        if self._advance(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _advance(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or game.num_tackle_zones_in(carrier) > 0
        ):
            return False
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            return False
        end_x = int(game.get_opp_endzone_x(self.my_team))
        here = abs(int(carrier.position.x) - end_x)
        certain_gain = -1
        best = None
        best_key = None
        try:
            paths = pf.get_all_paths(game, carrier, allow_team_reroll=True)
        except Exception:
            return False
        for path in paths:
            if path is None or len(path.steps) < 2:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            gain = here - abs(int(dest.x) - end_x)
            if gain < 1 or float(path.prob) < 0.5:
                continue
            zones = int(game.num_tackle_zones_at(carrier, dest))
            if float(path.prob) == 1 and zones == 0:
                if gain > certain_gain:
                    certain_gain = gain
                continue
            key = (gain, float(path.prob), -zones)
            if best_key is None or key > best_key:
                best_key = key
                best = path
        if best is None or certain_gain >= best_key[0]:
            return False
        self.actions = [start, *path_to_move_actions(game, carrier, best, do_assertions=False)]
        self.advance_stats["taken"] += 1
        return True
