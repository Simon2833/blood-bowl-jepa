"""Nagrywanie par (obs_t, obs_{t+k}) z meczów botbowl."""
from __future__ import annotations

import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Callable, Sequence

import botbowl
import numpy as np
import torch
from botbowl.ai.env import BotBowlEnv
from botbowl.core import Game, load_arena, load_rule_set, load_team_by_filename
from botbowl.core.model import Agent, Configuration, Team

from mag_bb.competition import competition_conf
from mag_bb.jepa.obs import observation_from_game
from mag_bb.jepa.progress import Heartbeat, log


def _load_teams(config: Configuration):
    ruleset = load_rule_set(config.ruleset, all_rules=False)
    home = load_team_by_filename("human", ruleset, board_size=config.pitch_max)
    away = load_team_by_filename("human", ruleset, board_size=config.pitch_max)
    return ruleset, home, away


class ObsBuffer:
    def __init__(
        self,
        env: BotBowlEnv,
        *,
        label: str = "",
        log_every_steps: int = 200,
        heartbeat_sec: float = 20.0,
    ):
        self.env = env
        self.spatial: list[np.ndarray] = []
        self.non_spatial: list[np.ndarray] = []
        self._label = label
        self._log_every_steps = log_every_steps
        self._heartbeat = Heartbeat(heartbeat_sec)

    def append(self, game: Game) -> None:
        obs = observation_from_game(self.env, game)
        if obs is None:
            return
        spatial, non_spatial = obs
        self.spatial.append(spatial)
        self.non_spatial.append(non_spatial)
        self._maybe_log_progress(game)

    def _maybe_log_progress(self, game: Game) -> None:
        n = len(self.spatial)
        hs = game.state.home_team.state.score
        aws = game.state.away_team.state.score
        msg = f"{self._label} obserwacji={n}, wynik {hs}-{aws}"
        if n % self._log_every_steps == 0:
            self._heartbeat.ping(msg)
        else:
            self._heartbeat.maybe_log(msg)


class RecordingAgent(Agent):
    """Opakowuje bota i zapisuje obserwacje przy każdym act()."""

    def __init__(self, inner: Agent, buffer: ObsBuffer):
        super().__init__(inner.name, human=inner.human, agent_id=inner.agent_id)
        self.inner = inner
        self.buffer = buffer

    def new_game(self, game: Game, team: Team) -> None:
        self.inner.new_game(game, team)

    def act(self, game: Game):
        self.buffer.append(game)
        return self.inner.act(game)

    def end_game(self, game: Game) -> None:
        self.inner.end_game(game)


def _build_pairs(
    spatial: np.ndarray,
    non_spatial: np.ndarray,
    ks: Sequence[int],
) -> dict[str, np.ndarray]:
    n = len(spatial)
    if n == 0:
        raise ValueError("Brak kroków w meczu — nie można zbudować par JEPA.")

    idx_t: list[int] = []
    idx_k: list[int] = []
    k_vals: list[int] = []
    for k in ks:
        if k <= 0:
            raise ValueError(f"k musi być dodatnie, dostałem {k}")
        for t in range(n - k):
            idx_t.append(t)
            idx_k.append(t + k)
            k_vals.append(k)

    return {
        "spatial_t": spatial[idx_t],
        "non_spatial_t": non_spatial[idx_t],
        "spatial_tk": spatial[idx_k],
        "non_spatial_tk": non_spatial[idx_k],
        "k": np.asarray(k_vals, dtype=np.int64),
    }


def _run_recorded_game(
    home: Agent,
    away: Agent,
    *,
    env: BotBowlEnv,
    buffer: ObsBuffer,
) -> None:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True

    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)

    home_rec = RecordingAgent(home, buffer)
    away_rec = RecordingAgent(away, buffer)

    game = botbowl.Game(
        uuid.uuid4().hex[:8],
        deepcopy(team_home),
        deepcopy(team_away),
        home_rec,
        away_rec,
        config,
        arena=arena,
        ruleset=ruleset,
    )
    game.init()

    while not game.state.game_over:
        time_left = game.get_seconds_left()
        if time_left is None or time_left > 0:
            action = game.actor.act(game)
            game.step(action)
        else:
            game.step(game._forced_action())


def record_game_transitions(
    home: Agent,
    away: Agent,
    *,
    ks: Sequence[int] = (1, 2, 3, 4, 5),
    env: BotBowlEnv | None = None,
    on_start: Callable[[], None] | None = None,
    heartbeat_sec: float = 20.0,
) -> dict[str, np.ndarray | dict]:
    env_conf = competition_conf()
    if env is None:
        env = BotBowlEnv(env_conf=env_conf)

    label = f"[{home.name} vs {away.name}]"
    if on_start is not None:
        on_start()

    buffer = ObsBuffer(
        env,
        label=label,
        heartbeat_sec=heartbeat_sec,
    )
    _run_recorded_game(home, away, env=env, buffer=buffer)

    log(f"{label} budowanie par (k={list(ks)}) z {len(buffer.spatial)} kroków...")

    spatial = np.stack(buffer.spatial)
    non_spatial = np.stack(buffer.non_spatial)
    pairs = _build_pairs(spatial, non_spatial, ks)
    pairs["meta"] = {
        "home_bot": home.name,
        "away_bot": away.name,
        "steps": len(buffer.spatial),
        "ks": list(ks),
    }
    return pairs


def save_transition_shard(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        for key, value in data.items()
        if key != "meta"
    }
    payload["meta"] = data["meta"]
    torch.save(payload, path)


def record_match_transitions(
    home: Agent,
    away: Agent,
    *,
    games: int,
    out_dir: Path,
    ks: Sequence[int] = (1, 2, 3, 4, 5),
    heartbeat_sec: float = 20.0,
) -> list[Path]:
    if games <= 0:
        raise ValueError("games musi być > 0")

    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Inicjalizacja BotBowlEnv (jednorazowo)...")
    t_env = time.monotonic()
    env_conf = competition_conf()
    env = BotBowlEnv(env_conf=env_conf)
    log(f"BotBowlEnv gotowy ({time.monotonic() - t_env:.1f}s)")

    saved: list[Path] = []
    t_all = time.monotonic()

    for i in range(games):
        home_agent = home if i % 2 == 0 else away
        away_agent = away if i % 2 == 0 else home
        game_no = i + 1
        t_game = time.monotonic()

        def _on_start() -> None:
            log(f"Mecz {game_no}/{games}: {home_agent.name} vs {away_agent.name} — start")

        data = record_game_transitions(
            home_agent,
            away_agent,
            ks=ks,
            env=env,
            on_start=_on_start,
            heartbeat_sec=heartbeat_sec,
        )
        meta = data["meta"]
        fname = (
            f"{meta['home_bot']}_vs_{meta['away_bot']}_"
            f"{meta['steps']}s_{uuid.uuid4().hex[:8]}.pt"
        )
        path = out_dir / fname
        save_transition_shard(path, data)
        saved.append(path)
        elapsed = time.monotonic() - t_game
        log(
            f"Mecz {game_no}/{games} gotowy ({elapsed:.1f}s): "
            f"steps={meta['steps']}, pairs={len(data['k'])} -> {path.name}"
        )

    total_elapsed = time.monotonic() - t_all
    log(f"Nagranie zakończone: {games} meczy w {total_elapsed:.1f}s")
    return saved
