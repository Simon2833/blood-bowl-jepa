"""Agent turniejowy: JEPA + gate vs noop (+ opcjonalnie situational gate)."""
from __future__ import annotations

from pathlib import Path

import botbowl
from botbowl import Game
from botbowl.core.model import Player, Square

from mag_bb.agents.formation_baseline import FormationBaselineBot, _path_to_move_actions
from mag_bb.agents.formations import is_offense_drive, pick_best_formation_jepa, queue_formation_moves
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint


def _noop_assignment(team) -> dict[Player, Square]:
    return {
        p: p.position
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    }


class FormationJepaTourBot(FormationBaselineBot):
    """
    Jak formation-jepa, ale ruch formacji tylko gdy JEPA score_delta(assignment)
    bije noop o GATE_DELTA. Opcjonalnie: tylko offense / tylko przy wlasnym BC.
    """

    BOT_ID = "formation-jepa-tour"
    CHECKPOINT: str | None = None
    TOP_K = 3
    DELTA_OVERRIDE = 0.020
    GATE_DELTA = 0.020
    PICK_MODE = "tie_break"
    BLEND_WEIGHT = 0.75
    MAX_FORMATION_MOVES = 1
    MIN_PATH_PROB = 0.50
    NOOP_GATE = True
    OFFENSE_ONLY = False
    REQUIRE_OWN_BC = False
    USE_NUDGES = False
    NUDGE_STEP = 1
    NUDGE_MAX_MOVERS = 2

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        if self.CHECKPOINT is None:
            raise RuntimeError("FormationJepaTourBot nie zarejestrowany — wywołaj register_bot()")
        self._scorer = get_jepa_scorer(self.CHECKPOINT)

    def _situation_ok(self, game: Game, *, offense: bool) -> bool:
        if self.OFFENSE_ONLY and not offense:
            return False
        if self.REQUIRE_OWN_BC:
            carrier = game.get_ball_carrier()
            if carrier is None or carrier.team != self.my_team:
                return False
        return True

    def _formation_step(self, game: Game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        if not self._situation_ok(game, offense=offense):
            return False

        _formation, assignment, _score = pick_best_formation_jepa(
            game,
            self.my_team,
            offense=offense,
            scorer=self._scorer,
            top_k=self.TOP_K,
            delta_override=self.DELTA_OVERRIDE,
            pick_mode=self.PICK_MODE,
            blend_weight=self.BLEND_WEIGHT,
            with_nudges=self.USE_NUDGES,
            nudge_step=self.NUDGE_STEP,
            nudge_max_movers=self.NUDGE_MAX_MOVERS,
        )
        if not assignment:
            return False

        if self.NOOP_GATE:
            noop = _noop_assignment(self.my_team)
            if not noop:
                return False
            best_j = self._scorer.score_delta(game, self.my_team, assignment)
            noop_j = self._scorer.score_delta(game, self.my_team, noop)
            if best_j <= noop_j + self.GATE_DELTA:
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
        gate_delta: float = 0.020,
        pick_mode: str = "tie_break",
        blend_weight: float = 0.75,
        max_formation_moves: int = 1,
        min_path_prob: float = 0.50,
        noop_gate: bool = True,
        offense_only: bool = False,
        require_own_bc: bool = False,
        use_nudges: bool = False,
        nudge_step: int = 1,
        nudge_max_movers: int = 2,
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
        cls.GATE_DELTA = gate_delta
        cls.PICK_MODE = pick_mode
        cls.BLEND_WEIGHT = blend_weight
        cls.MAX_FORMATION_MOVES = max_formation_moves
        cls.MIN_PATH_PROB = min_path_prob
        cls.NOOP_GATE = noop_gate
        cls.OFFENSE_ONLY = offense_only
        cls.REQUIRE_OWN_BC = require_own_bc
        cls.USE_NUDGES = use_nudges
        cls.NUDGE_STEP = nudge_step
        cls.NUDGE_MAX_MOVERS = nudge_max_movers
        clear_jepa_scorer_cache()
        import mag_bb.agents.jepa_scorer as js

        js.PROXY_STEPS = proxy_steps
        get_jepa_scorer(cls.CHECKPOINT)
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)
