"""Dwie ósemki: formacja bez limitu oraz sama ucieczka. Jedna ósemka limitu ze śladem utrat.

Kontra scripted. Pin bez zmiany. Jedna JVM nie jest tu potrzebna.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import botbowl  # noqa: E402
from botbowl.core import load_arena  # noqa: E402

from mag_bb.agents.figure_decide import FigureDecideBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.match import _load_teams  # noqa: E402
from mag_bb.trace.steps import hook_game, losses_from  # noqa: E402

OUT = ROOT / "runs" / "eval" / "figure_modes_8g.json"


def _play(mode: str, game_index: int) -> tuple[list[dict], int, int, dict]:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    ours = FigureDecideBot(f"figure-{mode}-{game_index}", mode=mode)
    other = make_bot("scripted")
    we_home = game_index % 2 == 0
    home, away = (ours, other) if we_home else (other, ours)
    game = botbowl.Game(
        f"{mode}-{game_index}",
        team_home,
        team_away,
        home,
        away,
        config,
        arena=arena,
        ruleset=ruleset,
    )
    rows: list[dict] = []

    def on_step(row, _before, _after):
        row["game"] = game_index
        row["step"] = len(rows) + 1
        rows.append(row)

    hook_game(game, ours, on_step, we_home=we_home)
    game.init()
    our_team = game.state.home_team if we_home else game.state.away_team
    us = int(our_team.state.score)
    them = int(game.get_opp_team(our_team).state.score)
    stats = dict(ours.fig_stats)
    return rows, us, them, stats


def _series(mode: str, games: int) -> dict:
    steps: list[dict] = []
    scores = []
    paths: list[int] = []
    gfis: list[int] = []
    taken = {"formation": 0, "escape": 0, "scripted": 0, "formation_carrier": 0}
    for i in range(games):
        rows, us, them, stats = _play(mode, i)
        steps.extend(rows)
        scores.append({"us": us, "them": them})
        taken["formation"] += int(stats["formation"])
        taken["escape"] += int(stats["escape"])
        taken["scripted"] += int(stats["scripted"])
        taken["formation_carrier"] += int(stats["formation_carrier"])
        paths.extend(stats["formation_path"])
        gfis.extend(stats["formation_gfi"])
        print(f"{mode} {i + 1}/{games} {us}-{them}", flush=True)
    lost = losses_from(steps)
    for row in lost:
        if row["actor"] != "us":
            row["source"] = "przeciwnik"
    wins = sum(1 for s in scores if s["us"] > s["them"])
    draws = sum(1 for s in scores if s["us"] == s["them"])
    return {
        "mode": mode,
        "games": games,
        "td_us": round(sum(s["us"] for s in scores) / games, 3),
        "td_them": round(sum(s["them"] for s in scores) / games, 3),
        "wdl": [wins, draws, games - wins - draws],
        "points": wins * 3 + draws,
        "opp_points": (games - wins - draws) * 3 + draws,
        "losses": len(lost),
        "loss_cause": {str(k): v for k, v in Counter(row["cause"] for row in lost).items()},
        "loss_source": {str(k): v for k, v in Counter(row["source"] for row in lost).items()},
        "loss_on_formation": sum(1 for row in lost if row["source"] == "formation"),
        "loss_on_escape": sum(1 for row in lost if row["source"] == "escape"),
        "formation_taken": taken["formation"],
        "escape_taken": taken["escape"],
        "scripted_kept": taken["scripted"],
        "formation_carrier": taken["formation_carrier"],
        "formation_path_over_3": sum(1 for n in paths if n > 3),
        "formation_with_gfi": sum(1 for n in gfis if n > 0),
        "formation_path_len": {str(k): v for k, v in Counter(paths).items()},
    }


def main() -> int:
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pin_changed": False,
        "capped_trace": _series("capped", 8),
        "open": [_series("open", 8), _series("open", 8)],
        "escape_only": [_series("escape", 8), _series("escape", 8)],
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
