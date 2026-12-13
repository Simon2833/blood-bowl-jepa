"""Osiem gier pin kontra drefsante: utraty piłki i koszt formacji.

Jedna JVM. Pin bez zmian. Wynik spisu, nie werdykt.
Gdy utraty siedzą na długiej ścieżce nosiciela, dwie ósemki z filtrem.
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

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.match import _load_teams  # noqa: E402
from mag_bb.trace.steps import attach_plan_trace, hook_game, losses_from  # noqa: E402

OUT = ROOT / "runs" / "eval" / "ball_loss_8g.json"


def _counts(values) -> dict:
    return {str(key): value for key, value in Counter(values).items()}


def _play(game_index: int, *, block_carrier: bool, max_path: int | None) -> tuple[list[dict], int, int]:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    ours = make_bot("formation-jepa-tour")
    if block_carrier:
        ours.block_carrier_formation = True
        ours.max_path_squares = max_path
    attach_plan_trace(ours)
    dref = make_bot("drefsante")
    we_home = game_index % 2 == 0
    home_agent, away_agent = (ours, dref) if we_home else (dref, ours)
    game = botbowl.Game(
        f"census-{game_index}",
        team_home,
        team_away,
        home_agent,
        away_agent,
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
    return rows, us, them


def _series(games: int, *, block_carrier: bool, max_path: int | None) -> dict:
    steps: list[dict] = []
    scores = []
    for i in range(games):
        rows, us, them = _play(i, block_carrier=block_carrier, max_path=max_path)
        steps.extend(rows)
        scores.append({"game": i, "us": us, "them": them})
        print(f"MECZ {i + 1}/{games} {us}-{them} krokow {len(rows)}", flush=True)
    lost = losses_from(steps)
    forms = [row for row in steps if row["source"] == "formation" and row["actor"] == "us"]
    long_carrier = [
        row
        for row in lost
        if row["source"] == "formation" and row["is_carrier"] and (
            (row["path_len"] or 0) > 3 or (row["gfi"] or 0) > 0
        )
    ]
    return {
        "games": games,
        "block_carrier": block_carrier,
        "max_path_squares": max_path,
        "scores": scores,
        "td_us": round(sum(s["us"] for s in scores) / games, 3),
        "td_them": round(sum(s["them"] for s in scores) / games, 3),
        "steps": len(steps),
        "losses": len(lost),
        "loss_cause": _counts(row["cause"] for row in lost),
        "loss_source": _counts(row["source"] for row in lost),
        "loss_moved_carrier": sum(1 for row in lost if row["is_carrier"]),
        "formation_steps": len(forms),
        "formation_carrier": sum(1 for row in forms if row["is_carrier"]),
        "formation_path_len": _counts(row["path_len"] for row in forms),
        "formation_gfi": _counts(row["gfi"] for row in forms),
        "formation_slot_left": _counts(row["slot_left"] for row in forms),
        "long_carrier_losses": len(long_carrier),
        "loss_rows": lost,
        "formation_rows": [
            {
                "game": row["game"],
                "step": row["step"],
                "half": row["half"],
                "us_turn": row["us_turn"],
                "role": row["role"],
                "is_carrier": row["is_carrier"],
                "path_len": row["path_len"],
                "path_prob": row["path_prob"],
                "gfi": row["gfi"],
                "slot_left": row["slot_left"],
                "poss_before": row["poss_before"],
                "poss_after": row["poss_after"],
            }
            for row in forms
        ],
    }


def _sits_on_long_carrier(summary: dict) -> bool:
    losses = summary["losses"]
    long_n = summary["long_carrier_losses"]
    if long_n < 2 or losses <= 0:
        return False
    return long_n >= 0.25 * losses


def main() -> int:
    summary = _series(8, block_carrier=False, max_path=None)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pin": "formation-jepa-tour",
        "census": {k: v for k, v in summary.items()},
        "long_carrier_path": _sits_on_long_carrier(summary),
        "followup": None,
    }
    print(
        json.dumps(
            {
                "losses": summary["losses"],
                "loss_cause": summary["loss_cause"],
                "loss_source": summary["loss_source"],
                "formation_steps": summary["formation_steps"],
                "formation_carrier": summary["formation_carrier"],
                "long_carrier_losses": summary["long_carrier_losses"],
                "td": [summary["td_us"], summary["td_them"]],
                "long_carrier_path": payload["long_carrier_path"],
            },
            indent=2,
        ),
        flush=True,
    )
    if payload["long_carrier_path"]:
        follow = []
        for name in ("a", "b"):
            print(f"FILTR {name}", flush=True)
            one = _series(8, block_carrier=True, max_path=3)
            follow.append(
                {
                    "series": name,
                    "td_us": one["td_us"],
                    "td_them": one["td_them"],
                    "losses": one["losses"],
                    "loss_cause": one["loss_cause"],
                    "loss_source": one["loss_source"],
                    "formation_steps": one["formation_steps"],
                    "formation_carrier": one["formation_carrier"],
                    "long_carrier_losses": one["long_carrier_losses"],
                    "scores": one["scores"],
                }
            )
        payload["followup"] = follow
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("KONIEC", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
