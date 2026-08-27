"""Agent formacji + heurystyczny scorer (bez JEPA)."""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl
from botbowl import Action, ActionType, Game

from mag_bb.agents.formations import is_offense_drive, pick_best_formation, queue_formation_moves

MIMIC_DIR = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"


def _scripted_bot_cls():
    if str(MIMIC_DIR) not in sys.path:
        sys.path.insert(0, str(MIMIC_DIR))
    from scripted_bot import ScriptedBot  # noqa: WPS433

    return ScriptedBot


def _path_to_move_actions():
    if str(MIMIC_DIR) not in sys.path:
        sys.path.insert(0, str(MIMIC_DIR))
    from scripted_bot import path_to_move_actions  # noqa: WPS433

    return path_to_move_actions


class FormationBaselineBot(_scripted_bot_cls()):
    BOT_ID = "formation-baseline"

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        self._formation_targets: dict = {}

    def _make_plan(self, game: Game, ball_carrier):
        super()._make_plan(game, ball_carrier)
        # Pełna heurystyka scripted ma pierwszeństwo; formacja tylko gdy scripted kończy turę
        if self.actions and self.actions[-1].action_type == ActionType.END_TURN:
            self.actions.clear()
            if self._formation_step(game):
                return
            self.actions.append(Action(ActionType.END_TURN))

    def _formation_step(self, game: Game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        _formation, assignment, _score = pick_best_formation(
            game, self.my_team, offense=offense
        )
        if not assignment:
            return False

        self._formation_targets = assignment
        return queue_formation_moves(
            game,
            self.my_team,
            assignment,
            self.actions,
            path_to_moves=_path_to_move_actions(),
        )

    @classmethod
    def register_bot(cls) -> None:
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)
