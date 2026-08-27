"""Kontrola A/B: scripted + clear residual + offense_only, bez JEPA i bez ruchów formacji."""
from __future__ import annotations

import botbowl
from botbowl import Game

from mag_bb.agents.formation_baseline import FormationBaselineBot
from mag_bb.agents.formations import is_offense_drive


class FormationConservativeBot(FormationBaselineBot):
    """
    Hipoteza #52: wygrana hybrid = pomijanie ruchów residual scripted.
    Ten bot robi tylko clear planu + END_TURN (jak hybrid przy gate_skip 100%),
    bez kosztownego JEPA ani puli kandydatów.
    """

    BOT_ID = "formation-conservative"
    OFFENSE_ONLY = True

    def _formation_step(self, game: Game) -> bool:
        if self.OFFENSE_ONLY and not is_offense_drive(game, self.my_team):
            return False
        return False

    @classmethod
    def register_bot(cls, *, offense_only: bool = True) -> None:
        cls.OFFENSE_ONLY = offense_only
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)
