"""Obserwacje Bot Bowl V z aktywnej gry (BotBowlEnv.get_state)."""
from __future__ import annotations

import numpy as np
from botbowl.ai.env import BotBowlEnv
from botbowl.core import Game


def observation_from_game(env: BotBowlEnv, game: Game) -> tuple[np.ndarray, np.ndarray] | None:
    if game.active_team is None:
        return None
    env.game = game
    try:
        spatial, non_spatial, _ = env.get_state()
    except AttributeError:
        return None
    return spatial.astype(np.float32, copy=False), non_spatial.astype(np.float32, copy=False)
