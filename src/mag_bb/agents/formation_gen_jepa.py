"""Agent: gen formacje + JEPA (tryb B) — scoring vs noop, egzekucja scripted paths."""
from __future__ import annotations

from pathlib import Path

import botbowl
from botbowl import Game

from mag_bb.agents.formation_baseline import _path_to_move_actions
from mag_bb.agents.formation_filters import AggregateFilterStats
from mag_bb.agents.formation_gen import FormationGenBot
from mag_bb.agents.formation_score_exec import execute_if_better
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint


class FormationGenJepaBot(FormationGenBot):
    BOT_ID = "formation-gen-jepa"
    CHECKPOINT: str | None = None
    DELTA_OVERRIDE = 0.0
    PICK_MODE = "jepa"
    TOP_K = 8
    MAX_FORMATION_MOVES = 1
    EXEC_PATH_PROB = 0.9

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        if self.CHECKPOINT is None:
            raise RuntimeError("FormationGenJepaBot nie zarejestrowany — wywołaj register_bot()")
        self._scorer = get_jepa_scorer(self.CHECKPOINT)

    def _formation_step(self, game: Game) -> bool:
        ok, stats, assignment = execute_if_better(
            game,
            self.my_team,
            self.actions,
            path_to_moves=_path_to_move_actions(),
            scorer=self._scorer,
            min_path_prob=self.MIN_PATH_PROB,
            exec_path_prob=self.EXEC_PATH_PROB,
            max_avg_dist=self.MAX_AVG_DIST,
            top_k=self.TOP_K,
            score_margin=self.SCORE_MARGIN,
            delta_override=self.DELTA_OVERRIDE,
            pick_mode=self.PICK_MODE,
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
    def register_bot(
        cls,
        checkpoint: Path | str | None = None,
        *,
        top_k: int = 8,
        delta_override: float = 0.0,
        pick_mode: str = "jepa",
        max_formation_moves: int = 1,
        min_path_prob: float = 0.25,
        exec_path_prob: float = 0.9,
        max_avg_dist: float = 8.0,
        score_margin: float = 0.5,
        proxy_steps: int = 3,
    ) -> None:
        ckpt = (
            resolve_jepa_checkpoint(checkpoint)
            if checkpoint is not None
            else resolve_jepa_checkpoint(pin="scripted")
        )
        cls.CHECKPOINT = str(ckpt)
        cls.TOP_K = top_k
        cls.DELTA_OVERRIDE = delta_override
        cls.PICK_MODE = pick_mode
        cls.MAX_FORMATION_MOVES = max_formation_moves
        cls.MIN_PATH_PROB = min_path_prob
        cls.EXEC_PATH_PROB = exec_path_prob
        cls.MAX_AVG_DIST = max_avg_dist
        cls.SCORE_MARGIN = score_margin
        clear_jepa_scorer_cache()
        import mag_bb.agents.jepa_scorer as js

        js.PROXY_STEPS = proxy_steps
        get_jepa_scorer(cls.CHECKPOINT)
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)
