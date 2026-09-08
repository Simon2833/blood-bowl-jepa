"""Hybrid agent: MimicBot templates + generated candidates → JEPA pick."""
from __future__ import annotations

from pathlib import Path

import botbowl
from botbowl import Game
from botbowl.core.model import Player, Square

from mag_bb.agents.formation_baseline import FormationBaselineBot, _path_to_move_actions
from mag_bb.agents.formation_hybrid import pick_best_hybrid_jepa
from mag_bb.agents.formations import is_offense_drive, queue_formation_moves
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint


def _noop_assignment(team) -> dict[Player, Square]:
    return {
        p: p.position
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    }


class FormationHybridJepaBot(FormationBaselineBot):
    """
    Hybrid: MimicBot templates + generated candidates in unified pool.
    JEPA scores all candidates from both sources, gate vs noop.
    """

    BOT_ID = "formation-hybrid-jepa"
    CHECKPOINT: str | None = None
    TOP_K = 8
    GATE_DELTA = 0.020
    PICK_MODE = "tie_break"
    BLEND_WEIGHT = 0.75
    MAX_FORMATION_MOVES = 1
    MIN_PATH_PROB = 0.50
    EXEC_PATH_PROB: float | None = None
    MAX_AVG_DIST = 8.0
    NOOP_GATE = True
    OFFENSE_ONLY = True
    TEMPLATES_ONLY = False
    GATE_DELTA_TEMPLATE: float | None = None
    GATE_DELTA_GENERATED: float | None = None
    TEMPLATE_BIAS = 0.0

    SOURCE_STATS: dict[str, int] = {
        "template": 0,
        "template_nudge": 0,
        "generated": 0,
        "unknown": 0,
    }
    PICKS = 0
    GATE_SKIPS = 0
    EXEC_FAILS = 0
    MOVES_EXECUTED = 0

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        if self.CHECKPOINT is None:
            raise RuntimeError("FormationHybridJepaBot nie zarejestrowany")
        self._scorer = get_jepa_scorer(self.CHECKPOINT)

    def _situation_ok(self, game: Game, *, offense: bool) -> bool:
        if self.OFFENSE_ONLY and not offense:
            return False
        return True

    def _formation_step(self, game: Game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        if not self._situation_ok(game, offense=offense):
            return False

        assignment, h, stats, source, j = pick_best_hybrid_jepa(
            game,
            self.my_team,
            scorer=self._scorer,
            offense=offense,
            min_path_prob=self.MIN_PATH_PROB,
            max_avg_dist=self.MAX_AVG_DIST,
            top_k=self.TOP_K,
            gate_delta=self.GATE_DELTA,
            pick_mode=self.PICK_MODE,
            blend_weight=self.BLEND_WEIGHT,
            templates_only=self.TEMPLATES_ONLY,
            template_bias=self.TEMPLATE_BIAS,
        )
        if not assignment:
            return False

        self.__class__.PICKS += 1
        key = source if source in self.SOURCE_STATS else "unknown"
        self.__class__.SOURCE_STATS[key] += 1

        if self.NOOP_GATE:
            noop = _noop_assignment(self.my_team)
            if not noop:
                return False
            noop_j = self._scorer.score_delta(game, self.my_team, noop)
            gate_delta = self._gate_delta_for_source(source)
            if j <= noop_j + gate_delta:
                self.__class__.GATE_SKIPS += 1
                return False

        exec_path = (
            self.MIN_PATH_PROB
            if self.EXEC_PATH_PROB is None
            else self.EXEC_PATH_PROB
        )
        self._formation_targets = assignment
        moved = queue_formation_moves(
            game,
            self.my_team,
            assignment,
            self.actions,
            path_to_moves=_path_to_move_actions(),
            max_moves=self.MAX_FORMATION_MOVES,
            min_path_prob=exec_path,
        )
        if moved:
            self.__class__.MOVES_EXECUTED += 1
        else:
            self.__class__.EXEC_FAILS += 1
        return moved

    def _gate_delta_for_source(self, source: str) -> float:
        if source in ("template", "template_nudge") and self.GATE_DELTA_TEMPLATE is not None:
            return self.GATE_DELTA_TEMPLATE
        if source == "generated" and self.GATE_DELTA_GENERATED is not None:
            return self.GATE_DELTA_GENERATED
        return self.GATE_DELTA

    @classmethod
    def reset_source_stats(cls) -> None:
        for k in cls.SOURCE_STATS:
            cls.SOURCE_STATS[k] = 0
        cls.PICKS = 0
        cls.GATE_SKIPS = 0
        cls.EXEC_FAILS = 0
        cls.MOVES_EXECUTED = 0

    @classmethod
    def get_source_stats(cls) -> dict[str, int | float]:
        picks = max(cls.PICKS, 1)
        tpl = cls.SOURCE_STATS["template"] + cls.SOURCE_STATS["template_nudge"]
        gen = cls.SOURCE_STATS["generated"]
        chosen = tpl + gen + cls.SOURCE_STATS["unknown"]
        passed_gate = max(picks - cls.GATE_SKIPS, 0)
        return {
            **cls.SOURCE_STATS,
            "picks": cls.PICKS,
            "gate_skips": cls.GATE_SKIPS,
            "exec_fails": cls.EXEC_FAILS,
            "moves_executed": cls.MOVES_EXECUTED,
            "pct_template": round(100.0 * tpl / chosen, 1) if chosen else 0.0,
            "pct_generated": round(100.0 * gen / chosen, 1) if chosen else 0.0,
            "gate_skip_rate": round(100.0 * cls.GATE_SKIPS / picks, 1),
            "exec_fail_rate": round(100.0 * cls.EXEC_FAILS / passed_gate, 1)
            if passed_gate
            else 0.0,
        }

    @classmethod
    def register_bot(
        cls,
        checkpoint: Path | str | None = None,
        *,
        top_k: int = 8,
        gate_delta: float = 0.020,
        pick_mode: str = "tie_break",
        blend_weight: float = 0.75,
        max_formation_moves: int = 1,
        min_path_prob: float = 0.50,
        exec_path_prob: float | None = None,
        max_avg_dist: float = 8.0,
        noop_gate: bool = True,
        offense_only: bool = True,
        proxy_steps: int = 3,
        gate_delta_template: float | None = None,
        gate_delta_generated: float | None = None,
        template_bias: float = 0.0,
        templates_only: bool = False,
    ) -> None:
        ckpt = (
            resolve_jepa_checkpoint(checkpoint)
            if checkpoint is not None
            else resolve_jepa_checkpoint(pin="scripted")
        )
        cls.CHECKPOINT = str(ckpt)
        cls.TOP_K = top_k
        cls.GATE_DELTA = gate_delta
        cls.PICK_MODE = pick_mode
        cls.BLEND_WEIGHT = blend_weight
        cls.MAX_FORMATION_MOVES = max_formation_moves
        cls.MIN_PATH_PROB = min_path_prob
        cls.EXEC_PATH_PROB = exec_path_prob
        cls.MAX_AVG_DIST = max_avg_dist
        cls.NOOP_GATE = noop_gate
        cls.OFFENSE_ONLY = offense_only
        cls.GATE_DELTA_TEMPLATE = gate_delta_template
        cls.GATE_DELTA_GENERATED = gate_delta_generated
        cls.TEMPLATE_BIAS = template_bias
        cls.TEMPLATES_ONLY = templates_only
        clear_jepa_scorer_cache()
        import mag_bb.agents.jepa_scorer as js

        js.PROXY_STEPS = proxy_steps
        get_jepa_scorer(cls.CHECKPOINT)
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)


class FormationHybridTemplateJepaBot(FormationHybridJepaBot):
    """Hybrid z pulą tylko MimicBot templates (bez generated)."""

    BOT_ID = "formation-hybrid-template-jepa"
    TEMPLATES_ONLY = True
    SOURCE_STATS: dict[str, int] = {
        "template": 0,
        "template_nudge": 0,
        "generated": 0,
        "unknown": 0,
    }
    PICKS = 0
    GATE_SKIPS = 0
    EXEC_FAILS = 0
    MOVES_EXECUTED = 0
