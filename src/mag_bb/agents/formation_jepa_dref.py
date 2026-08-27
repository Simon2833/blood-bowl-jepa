"""Agent formacji + JEPA — wariant agresywny pod drefsante (blend + więcej ruchów)."""
from __future__ import annotations

import json
from pathlib import Path

import botbowl

from mag_bb.agents.formation_jepa import FormationJepaBot
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

ROOT = Path(__file__).resolve().parents[3]
DREF_STREAK_CONFIG = ROOT / "runs" / "eval" / "dref_streak_config.json"


class FormationJepaDrefBot(FormationJepaBot):
    """Większy wpływ JEPA i 2 ruchy formacji / turę — tuning pod silnych przeciwników."""

    BOT_ID = "formation-jepa-dref"
    TOP_K = 6
    DELTA_OVERRIDE = 0.005
    PICK_MODE = "blend"
    BLEND_WEIGHT = 2.0
    MAX_FORMATION_MOVES = 3
    MIN_PATH_PROB = 0.22

    @classmethod
    def register_bot(
        cls,
        checkpoint: Path | str | None = None,
        *,
        top_k: int | None = None,
        delta_override: float | None = None,
        pick_mode: str | None = None,
        blend_weight: float | None = None,
        max_formation_moves: int | None = None,
        min_path_prob: float | None = None,
        proxy_steps: int | None = None,
    ) -> None:
        pin_kw: dict = {}
        if DREF_STREAK_CONFIG.is_file():
            try:
                pin_kw = json.loads(DREF_STREAK_CONFIG.read_text(encoding="utf-8")).get(
                    "config", {}
                )
            except (json.JSONDecodeError, OSError):
                pin_kw = {}

        kw = {
            "top_k": top_k if top_k is not None else pin_kw.get("top_k", cls.TOP_K),
            "delta_override": (
                delta_override
                if delta_override is not None
                else pin_kw.get("delta_override", cls.DELTA_OVERRIDE)
            ),
            "pick_mode": pick_mode if pick_mode is not None else pin_kw.get("pick_mode", cls.PICK_MODE),
            "blend_weight": (
                blend_weight
                if blend_weight is not None
                else pin_kw.get("blend_weight", cls.BLEND_WEIGHT)
            ),
            "max_formation_moves": (
                max_formation_moves
                if max_formation_moves is not None
                else pin_kw.get("max_formation_moves", cls.MAX_FORMATION_MOVES)
            ),
            "min_path_prob": (
                min_path_prob
                if min_path_prob is not None
                else pin_kw.get("min_path_prob", cls.MIN_PATH_PROB)
            ),
            "proxy_steps": (
                proxy_steps if proxy_steps is not None else pin_kw.get("proxy_steps", 5)
            ),
        }

        pin_ckpt = None
        if checkpoint is None and DREF_STREAK_CONFIG.is_file():
            try:
                raw = json.loads(DREF_STREAK_CONFIG.read_text(encoding="utf-8")).get(
                    "checkpoint"
                )
                if raw:
                    pin_ckpt = Path(raw)
            except (json.JSONDecodeError, OSError):
                pin_ckpt = None

        ckpt = (
            resolve_jepa_checkpoint(checkpoint or pin_ckpt)
            if (checkpoint is not None or pin_ckpt is not None)
            else resolve_jepa_checkpoint(pin="best")
        )
        cls.CHECKPOINT = str(ckpt)
        cls.TOP_K = int(kw["top_k"])
        cls.DELTA_OVERRIDE = float(kw["delta_override"])
        cls.PICK_MODE = str(kw["pick_mode"])
        cls.BLEND_WEIGHT = float(kw["blend_weight"])
        cls.MAX_FORMATION_MOVES = int(kw["max_formation_moves"])
        cls.MIN_PATH_PROB = float(kw["min_path_prob"])
        clear_jepa_scorer_cache()
        import mag_bb.agents.jepa_scorer as js

        js.PROXY_STEPS = int(kw["proxy_steps"])
        get_jepa_scorer(cls.CHECKPOINT)
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)


__all__ = ["FormationJepaDrefBot"]
