"""Najpierw podanie, a gdy nie ma komu, jedno wyjście przed nosiciela.

Podanie jest takie jak w relay. Wyjście jest takie jak w lead i wchodzi raz na turę,
dopiero gdy nikt nie stoi dość blisko do podania.
"""
from __future__ import annotations

from mag_bb.agents.lead import LeadBot
from mag_bb.agents.relay import RelayBot


class OutletBot(RelayBot):
    def __init__(self, name: str):
        super().__init__(name)
        self.lead_stats = {"taken": 0}
        self._led = None

    def _make_plan(self, game, ball_carrier):
        self.relay_stats["plans"] += 1
        if self._score_relay(game, ball_carrier):
            return
        if self._relay(game, ball_carrier):
            return
        if LeadBot._lead(self, game, ball_carrier):
            return
        super(RelayBot, self)._make_plan(game, ball_carrier)
