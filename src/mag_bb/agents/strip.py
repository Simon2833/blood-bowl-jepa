"""Blitz w ich nosiciela poniżej progu scripted.

Scripted blitzuje dowolny cel dopiero przy wyniku 1.25, więc jednokostkowy
blok zawodnika z Blockiem zwykle odpada. Tu, gdy piłka jest u nich, po
wstaniu z krycia bierzemy dojście do nosiciela o szansie co najmniej 0.67
i wyniku bloku co najmniej 0.9.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType, Skill

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402


class StripBot(ScriptedBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.strip_stats = {"taken": 0, "plans": 0}

    def _make_plan(self, game, ball_carrier):
        self.strip_stats["plans"] += 1
        if self._stand(game):
            return
        if self._strip(game, ball_carrier):
            return
        super()._make_plan(game, ball_carrier)

    def _stand(self, game) -> bool:
        for player in self.my_team.players:
            if (
                player.position is not None
                and not player.state.up
                and not player.state.stunned
                and not player.state.used
                and game.num_tackle_zones_in(player) > 0
            ):
                start = Action(ActionType.START_MOVE, player=player)
                if not game._is_action_allowed(start):
                    continue
                self.actions = [start, Action(ActionType.STAND_UP)]
                return True
        return False

    def _strip(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team == self.my_team
            or carrier.position is None
            or not carrier.state.up
            or not game.is_blitz_available()
        ):
            return False
        best = None
        best_score = 0.9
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
                if path is None or len(path.steps) < 2 or float(path.prob) < 0.67:
                    continue
                if game.get_player_at(path.get_last_step()) is not carrier:
                    continue
                origin = path.steps[-2]
                try:
                    p_self, p_opp, p_fumble_self, p_fumble_opp = game.get_blitz_probs(
                        blitzer, origin, carrier
                    )
                except Exception:
                    continue
                arrive = float(path.prob)
                score = arrive * (1 - p_self) + arrive * p_opp + p_fumble_opp * arrive - p_fumble_self
                if score < best_score:
                    continue
                best_score = score
                best = (blitzer, path, start)
        if best is None:
            return False
        blitzer, path, start = best
        self.actions = [start, *path_to_move_actions(game, blitzer, path, do_assertions=False)]
        self.strip_stats["taken"] += 1
        return True
