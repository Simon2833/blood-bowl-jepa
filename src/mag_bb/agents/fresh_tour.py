"""Tour z świeżą predykcją JEPA. Pin zostaje na kluczu samej tury.

W teście klucz obejmuje pozycje zawodników. Obie delty są liczone.
Bot gra świeżą. Różnica znaku jest tylko licznikiem.
"""
from __future__ import annotations

from botbowl.core.game import Game

from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot
from mag_bb.agents.jepa_scorer import JEPAFormationScorer


class FreshTourBot(FormationJepaTourBot):
    def __init__(self, name: str | None = None):
        super().__init__(name or "fresh-tour")
        self._scorer = JEPAFormationScorer.from_checkpoint(self.CHECKPOINT, fresh=True)

    def _formation_step(self, game: Game) -> bool:
        moved = super()._formation_step(game)
        if moved:
            self._scorer.fresh_stats["formation_moves"] += 1
        return moved
