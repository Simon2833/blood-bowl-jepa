"""Smoke test botbowl — uruchom: python scripts/verify_env.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from botbowl.ai.env import BotBowlEnv, EnvConf  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402


def _legal_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        raise RuntimeError("Brak legalnych akcji w action_mask")
    return int(rng.choice(legal))


def _check(label: str, env: BotBowlEnv, max_steps: int, seed: int) -> None:
    env.reset()
    spatial, non_spatial, mask = env.get_state()
    n_legal = int(mask.sum())
    print(
        f"{label}: spatial={spatial.shape} non_spatial={non_spatial.shape} "
        f"action_dim={mask.shape[0]} legal={n_legal}"
    )
    rng = np.random.default_rng(seed)
    steps = 0
    done = False
    while steps < max_steps and not done:
        _, _, mask = env.get_state()
        _, _, done, _ = env.step(_legal_action(mask, rng))
        steps += 1
    print(f"  episode: steps={steps} done={done}")


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    _check("gym-11", BotBowlEnv(EnvConf(size=11)), max_steps=500, seed=42)
    _check("competition", BotBowlEnv(competition_conf()), max_steps=500, seed=42)
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
