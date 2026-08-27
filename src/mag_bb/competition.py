"""Konfiguracja Bot Bowl V (bot-bowl.json)."""
from __future__ import annotations

from botbowl.ai.env import EnvConf
from botbowl.core import load_config


def competition_conf(*, pathfinding: bool | None = None) -> EnvConf:
    conf = EnvConf(size=11, pathfinding=False)
    conf.config = load_config("bot-bowl")
    if pathfinding is not None:
        conf.config.pathfinding_enabled = pathfinding
    return conf
