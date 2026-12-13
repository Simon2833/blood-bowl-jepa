"""Pary obrazków: lewo nasz wykonany ruch, prawo wykonany ruch drefsante.

Jedna gra pinu przeciw drefsante. Zapisuje tury, w których ktoś naprawdę
zmienił pole. Pin i CHECKPOINT_SCRIPTED bez zmian.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import botbowl  # noqa: E402

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.match import _load_teams  # noqa: E402
from mag_bb.viz.formation_plot import draw_executed_move_pair, save_comparison_png  # noqa: E402
from botbowl.core import load_arena  # noqa: E402

OUT = ROOT / "export" / "dref_move_pairs"
PAIRS = 8


def _role(player) -> str:
    role = getattr(player, "position_type", None) or getattr(player, "role", None)
    text = str(role) if role is not None else "?"
    return text.replace("Role.", "")[:3]


def _shot(game, actor: str) -> dict:
    rows = []
    for team, side in (
        (game.state.home_team, "us"),
        (game.state.away_team, "them"),
    ):
        for player in team.players:
            if player.position is None:
                continue
            rows.append(
                {
                    "id": player.player_id,
                    "role": _role(player),
                    "x": int(player.position.x),
                    "y": int(player.position.y),
                    "side": side,
                }
            )
    ball = game.get_ball_position()
    turn = game.state.home_team.state.turn if actor == "us" else game.state.away_team.state.turn
    return {
        "actor": actor,
        "turn": int(turn),
        "start": rows,
        "end": rows,
        "ball_start": None if ball is None else (int(ball.x), int(ball.y)),
        "moved": 0,
    }


def _moved(turn: dict) -> int:
    end = {row["id"]: row for row in turn["end"]}
    count = 0
    for row in turn["start"]:
        after = end.get(row["id"])
        if after is None:
            continue
        if after["x"] != row["x"] or after["y"] != row["y"]:
            if row["side"] == turn["actor"]:
                count += 1
    return count


def main() -> int:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    home = make_bot("formation-jepa-tour")
    away = make_bot("drefsante")
    game = botbowl.Game(
        "1",
        team_home,
        team_away,
        home,
        away,
        config,
        arena=arena,
        ruleset=ruleset,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    state = {
        "open_turn": None,
        "open_side": None,
        "ready": {},
        "saved": 0,
    }

    def _close(side_now: str | None) -> None:
        turn = state["open_turn"]
        if turn is not None and game.state.round >= 1:
            turn["end"] = _shot(game, turn["actor"])["start"]
            turn["moved"] = _moved(turn)
            if turn["moved"] > 0:
                state["ready"][turn["actor"]] = turn
        state["open_side"] = side_now
        state["open_turn"] = (
            _shot(game, side_now) if side_now is not None and game.state.round >= 1 else None
        )
        ready = state["ready"]
        if ready.get("us") and ready.get("them") and state["saved"] < PAIRS:
            state["saved"] += 1
            figure = draw_executed_move_pair(game, ready["us"], ready["them"])
            path = OUT / f"pair_{state['saved']:02d}.png"
            save_comparison_png(path, figure, dpi=120)
            print(
                f"ZAPIS {path.name} my tura {ready['us']['turn']} "
                f"ruchy {ready['us']['moved']} | drefsante tura {ready['them']['turn']} "
                f"ruchy {ready['them']['moved']}",
                flush=True,
            )
            state["ready"] = {}

    def _wrap(agent, side: str):
        original = agent.act

        def act(game_):
            if state["open_side"] != side:
                _close(side)
            return original(game_)

        agent.act = act

    _wrap(home, "us")
    _wrap(away, "them")
    game.init()
    print(
        f"KONIEC par {state['saved']} wynik {game.state.home_team.state.score}"
        f"-{game.state.away_team.state.score}",
        flush=True,
    )
    return 0 if state["saved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
