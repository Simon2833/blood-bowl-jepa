"""Throughput BotBowlEnv (steps/s) — domyślnie competition size=11."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from botbowl.ai.env import BotBowlEnv, EnvConf  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402


def _legal_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(np.flatnonzero(mask)))


def benchmark(env: BotBowlEnv, steps: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    env.reset()
    done = False
    t0 = time.perf_counter()
    for _ in range(steps):
        if done:
            env.reset()
            done = False
        _, _, mask = env.get_state()
        _, _, done, _ = env.step(_legal_action(mask, rng))
    elapsed = time.perf_counter() - t0
    return steps / elapsed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--competition", action="store_true", help="bot-bowl.json (domyślnie: gym-11)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    label = "competition" if args.competition else "gym-11"
    env = BotBowlEnv(competition_conf() if args.competition else EnvConf(size=11))
    sps = benchmark(env, args.steps, args.seed)
    print(f"{label} steps={args.steps} -> {sps:.1f} steps/s")


if __name__ == "__main__":
    main()
