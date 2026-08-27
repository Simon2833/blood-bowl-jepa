"""Agent formacji + JEPA scorer (hybryda heurystyka + world model)."""
from __future__ import annotations

from pathlib import Path

import botbowl

from mag_bb.agents.formation_baseline import FormationBaselineBot, _path_to_move_actions
from mag_bb.agents.formations import is_offense_drive, pick_best_formation_jepa, queue_formation_moves
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint
from botbowl import Game


class FormationJepaBot(FormationBaselineBot):
    BOT_ID = "formation-jepa"
    CHECKPOINT: str | None = None
    TOP_K = 3
    DELTA_OVERRIDE = 0.020
    PICK_MODE = "tie_break"
    BLEND_WEIGHT = 0.75
    MAX_FORMATION_MOVES = 1
    MIN_PATH_PROB = 0.33

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        if self.CHECKPOINT is None:
            raise RuntimeError("FormationJepaBot nie zarejestrowany — wywołaj register_bot()")
        self._scorer = get_jepa_scorer(self.CHECKPOINT)

    def _formation_step(self, game: Game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        _formation, assignment, _score = pick_best_formation_jepa(
            game,
            self.my_team,
            offense=offense,
            scorer=self._scorer,
            top_k=self.TOP_K,
            delta_override=self.DELTA_OVERRIDE,
            pick_mode=self.PICK_MODE,
            blend_weight=self.BLEND_WEIGHT,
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
            max_moves=self.MAX_FORMATION_MOVES,
            min_path_prob=self.MIN_PATH_PROB,
        )

    @classmethod
    def register_bot(
        cls,
        checkpoint: Path | str | None = None,
        *,
        top_k: int = 3,
        delta_override: float = 0.020,
        pick_mode: str = "tie_break",
        blend_weight: float = 0.75,
        max_formation_moves: int = 1,
        min_path_prob: float = 0.33,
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
        cls.BLEND_WEIGHT = blend_weight
        cls.MAX_FORMATION_MOVES = max_formation_moves
        cls.MIN_PATH_PROB = min_path_prob
        clear_jepa_scorer_cache()
        import mag_bb.agents.jepa_scorer as js

        js.PROXY_STEPS = proxy_steps
        get_jepa_scorer(cls.CHECKPOINT)
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)
