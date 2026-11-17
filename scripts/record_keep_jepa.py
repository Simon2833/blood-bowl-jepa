"""Pary z etykietą: punkt, oddanie, albo zatrzymana piłka bliżej strefy.

Zapis do data/jepa/keep_cond. Starych par z action_cond nie mieszamy.
Źródło: bot podania kontra drefsante. Pin v1 nietknięty.
"""
from __future__ import annotations

import sys
import uuid
from copy import deepcopy
from pathlib import Path

import botbowl
import numpy as np
import torch
from botbowl import ActionType
from botbowl.ai.env import BotBowlEnv
from botbowl.core import load_arena, load_rule_set, load_team_by_filename
from botbowl.core.model import Agent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.relay import RelayBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.jepa.obs import observation_from_game  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

OUT = ROOT / "data" / "jepa" / "keep_cond"
_MOVE_TYPES = {ActionType.MOVE, ActionType.PASS, ActionType.HANDOFF}
_INTERRUPT = {
    ActionType.USE_REROLL,
    ActionType.DONT_USE_REROLL,
    ActionType.USE_SKILL,
    ActionType.DONT_USE_SKILL,
    ActionType.USE_APOTHECARY,
    ActionType.DONT_USE_APOTHECARY,
    ActionType.SELECT_ATTACKER_DOWN,
    ActionType.SELECT_BOTH_DOWN,
    ActionType.SELECT_PUSH,
    ActionType.SELECT_DEFENDER_STUMBLES,
    ActionType.SELECT_DEFENDER_DOWN,
    ActionType.PUSH,
}


def _dist(game, home: bool):
    carrier = game.get_ball_carrier()
    if carrier is None or carrier.position is None:
        return None
    team = game.state.home_team if home else game.state.away_team
    if carrier.team != team:
        return None
    return int(game.get_distance_to_endzone(carrier))


def _obs(env: BotBowlEnv, game):
    got = observation_from_game(env, game)
    if got is None:
        return None
    spatial, non_spatial = got
    return spatial.astype(np.float16, copy=False), non_spatial.astype(np.float16, copy=False)


def _proc_name(game) -> str:
    try:
        if game.state.stack.is_empty():
            return ""
        return type(game.get_procedure()).__name__
    except Exception:
        return ""


def _interrupt(game) -> bool:
    types = {choice.action_type for choice in game.get_available_actions()}
    return bool(types) and types <= _INTERRUPT


def _actor(game, action):
    player = action.player
    if player is not None and player.position is not None:
        return player
    active = game.get_active_player()
    if active is not None and active.position is not None:
        return active
    return None


def _simulate(env, game, action):
    if action.action_type not in _MOVE_TYPES or action.position is None:
        return None
    if action.action_type == ActionType.MOVE:
        player = _actor(game, action)
        if player is None:
            return None
        origin = game.get_square(player.position.x, player.position.y)
        ball = game.get_ball_at(player.position) if game.has_ball(player) else None
        carried = bool(ball.is_carried) if ball is not None else False
        try:
            game.move(player, action.position)
            return _obs(env, game)
        finally:
            if player.position != origin:
                game.move(player, origin)
            if ball is not None:
                if ball.position != origin:
                    game.move(ball, origin)
                ball.is_carried = carried
    ball_pos = game.get_ball_position()
    if ball_pos is None:
        return None
    ball = game.get_ball_at(ball_pos)
    if ball is None:
        return None
    origin = game.get_square(ball_pos.x, ball_pos.y)
    carried = bool(ball.is_carried)
    try:
        game.move(ball, action.position)
        return _obs(env, game)
    finally:
        if ball.position != origin:
            game.move(ball, origin)
        ball.is_carried = carried


class _Log:
    def __init__(self, env: BotBowlEnv):
        self.env = env
        self.rows: list = []
        self.pending = None
        self.seen = (0, 0)

    def reset(self) -> None:
        self.rows = []
        self.pending = None
        self.seen = (0, 0)

    def before(self, game) -> None:
        if _interrupt(game):
            return
        proc = _proc_name(game)
        inside = proc in {
            "MoveAction",
            "BlitzAction",
            "PassAction",
            "HandoffAction",
            "FoulAction",
            "EndPlayerTurn",
            "GFI",
            "Dodge",
            "Pickup",
        }
        self._harvest(game, drop_quiet=not inside)

    def after(self, game, action) -> None:
        if _interrupt(game) or action.action_type not in _MOVE_TYPES or action.position is None:
            return
        if game.active_team is None:
            return
        now = _obs(self.env, game)
        after = _simulate(self.env, game, action)
        if now is None or after is None:
            return
        player = _actor(game, action)
        had_ball = bool(player is not None and game.has_ball(player))
        if action.action_type in (ActionType.PASS, ActionType.HANDOFF):
            had_ball = True
        self.pending = {
            "now_s": now[0],
            "now_n": now[1],
            "after_s": after[0],
            "after_n": after[1],
            "home": game.active_team == game.state.home_team,
            "had_ball": had_ball,
            "score_home": int(game.state.home_team.state.score),
            "score_away": int(game.state.away_team.state.score),
            "dist": _dist(game, game.active_team == game.state.home_team),
        }

    def _harvest(self, game, drop_quiet: bool) -> None:
        row = self.pending
        if row is None:
            return
        home_score = int(game.state.home_team.state.score)
        away_score = int(game.state.away_team.state.score)
        gained = home_score > row["score_home"] if row["home"] else away_score > row["score_away"]
        carrier = game.get_ball_carrier()
        still = carrier is not None and (carrier.team == game.state.home_team) == row["home"]
        later = _dist(game, row["home"])
        if gained:
            label = 1
        elif row["had_ball"] and not still:
            label = -1
        elif (
            still
            and row["dist"] is not None
            and later is not None
            and later < row["dist"]
        ):
            label = 2
        elif drop_quiet:
            self.pending = None
            return
        else:
            return
        self.pending = None
        row["label"] = label
        self.rows.append(row)


class _Trace(Agent):
    def __init__(self, inner: Agent, board: _Log):
        super().__init__(inner.name, human=False, agent_id=inner.agent_id)
        self.inner = inner
        self.board = board

    def new_game(self, game, team) -> None:
        self.inner.new_game(game, team)

    def end_game(self, game) -> None:
        self.board.before(game)
        self.inner.end_game(game)

    def act(self, game):
        self.board.before(game)
        action = self.inner.act(game)
        self.board.after(game, action)
        return action


def _save(rows: list, home: str, away: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "now_s": torch.from_numpy(np.stack([r["now_s"] for r in rows])),
        "now_n": torch.from_numpy(np.stack([r["now_n"] for r in rows])),
        "after_s": torch.from_numpy(np.stack([r["after_s"] for r in rows])),
        "after_n": torch.from_numpy(np.stack([r["after_n"] for r in rows])),
        "label": torch.tensor([r["label"] for r in rows], dtype=torch.int8),
        "meta": {"home_bot": home, "away_bot": away, "rows": len(rows)},
    }
    path = OUT / f"{home}_vs_{away}_{len(rows)}r_{uuid.uuid4().hex[:8]}.pt"
    torch.save(payload, path)
    return path


def _play(home: Agent, away: Agent):
    conf = competition_conf()
    config = conf.config
    config.competition_mode = True
    ruleset = load_rule_set(config.ruleset, all_rules=False)
    team_home = load_team_by_filename("human", ruleset, board_size=config.pitch_max)
    team_away = load_team_by_filename("human", ruleset, board_size=config.pitch_max)
    game = botbowl.Game(
        uuid.uuid4().hex[:8],
        deepcopy(team_home),
        deepcopy(team_away),
        home,
        away,
        config,
        arena=load_arena(config.arena),
        ruleset=ruleset,
    )
    game.init()
    while not game.state.game_over:
        time_left = game.get_seconds_left()
        if time_left is None or time_left > 0:
            game.step(game.actor.act(game))
        else:
            game.step(game._forced_action())
    return int(game.state.home_team.state.score), int(game.state.away_team.state.score)


def main() -> int:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    env = BotBowlEnv(env_conf=competition_conf())
    bot_a = RelayBot("relay")
    bot_b = make_bot("drefsante")
    board = _Log(env)
    pos = keep = neg = 0
    for i in range(games):
        board.reset()
        home_bot = bot_a if i % 2 == 0 else bot_b
        away_bot = bot_b if i % 2 == 0 else bot_a
        score = _play(_Trace(home_bot, board), _Trace(away_bot, board))
        labels = [r["label"] for r in board.rows]
        p = sum(1 for x in labels if x == 1)
        k = sum(1 for x in labels if x == 2)
        n = sum(1 for x in labels if x < 0)
        pos += p
        keep += k
        neg += n
        path = _save(board.rows, home_bot.name, away_bot.name) if board.rows else None
        log(f"mecz {i + 1}/{games} wynik {score[0]}-{score[1]} +{p} dojscie {k} -{n} -> {path.name if path else 'pusto'}")
    log(f"razem +{pos} dojscie {keep} -{neg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
