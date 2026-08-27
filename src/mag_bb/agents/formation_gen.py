"""Agent: generowane formacje (tryb B) — scoring vs noop, egzekucja scripted paths."""
from __future__ import annotations

import botbowl
from botbowl import Game

from mag_bb.agents.formation_baseline import FormationBaselineBot, _path_to_move_actions
from mag_bb.agents.formation_filters import AggregateFilterStats
from mag_bb.agents.formation_score_exec import execute_if_better


class FormationGenBot(FormationBaselineBot):
    """B: ScriptedBot ma pierwszeństwo; przy END_TURN formacja tylko jeśli score > noop."""

    BOT_ID = "formation-gen"
    MAX_FORMATION_MOVES = 1
    MIN_PATH_PROB = 0.25
    EXEC_PATH_PROB = 0.9
    TOP_K = 8
    MAX_AVG_DIST = 8.0
    SCORE_MARGIN = 0.5
    LAST_FILTER_STATS = None
    AGG_FILTER_STATS: AggregateFilterStats | None = None

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        if type(self).AGG_FILTER_STATS is None:
            type(self).AGG_FILTER_STATS = AggregateFilterStats()

    def _formation_step(self, game: Game) -> bool:
        ok, stats, assignment = execute_if_better(
            game,
            self.my_team,
            self.actions,
            path_to_moves=_path_to_move_actions(),
            scorer=None,
            min_path_prob=self.MIN_PATH_PROB,
            exec_path_prob=self.EXEC_PATH_PROB,
            max_avg_dist=self.MAX_AVG_DIST,
            top_k=self.TOP_K,
            score_margin=self.SCORE_MARGIN,
            pick_mode="heuristic",
            max_moves=self.MAX_FORMATION_MOVES,
        )
        type(self).LAST_FILTER_STATS = stats
        agg = type(self).AGG_FILTER_STATS
        if agg is not None:
            agg.add(stats, picked=ok)
        if ok:
            self._formation_targets = assignment
        return ok

    @classmethod
    def reset_diagnostics(cls) -> None:
        cls.AGG_FILTER_STATS = AggregateFilterStats()
        cls.LAST_FILTER_STATS = None

    @classmethod
    def register_bot(
        cls,
        *,
        max_formation_moves: int = 1,
        min_path_prob: float = 0.25,
        exec_path_prob: float = 0.9,
        top_k: int = 8,
        max_avg_dist: float = 8.0,
        score_margin: float = 0.5,
    ) -> None:
        cls.MAX_FORMATION_MOVES = max_formation_moves
        cls.MIN_PATH_PROB = min_path_prob
        cls.EXEC_PATH_PROB = exec_path_prob
        cls.TOP_K = top_k
        cls.MAX_AVG_DIST = max_avg_dist
        cls.SCORE_MARGIN = score_margin
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)
