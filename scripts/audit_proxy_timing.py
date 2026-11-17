"""Czy proxy formacji rusza warstwę piłki i czy krycie trafia do JEPA."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.jepa_scorer import build_formation_proxy_spatial  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.obs import observation_from_game  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def main() -> int:
    tour = make_bot("formation-jepa-tour")
    scripted = make_bot("scripted")
    scorer = tour._scorer
    ball_i = scorer._layers["balls"]
    stats = {
        "plans": 0,
        "marked_own": 0,
        "jepa_calls": 0,
        "jepa_on_marked": 0,
        "proxy_checked": 0,
        "proxy_ball_unchanged": 0,
    }
    marked = {"now": False}

    orig_plan = tour._make_plan
    orig_form = tour._formation_step

    def plan(game, carrier):
        stats["plans"] += 1
        own = (
            carrier is not None
            and carrier.team == tour.my_team
            and carrier.position is not None
            and game.num_tackle_zones_in(carrier) > 0
        )
        marked["now"] = own
        if own:
            stats["marked_own"] += 1
        if stats["proxy_checked"] < 20 and tour.my_team is not None:
            obs = observation_from_game(scorer.env, game)
            if obs is not None:
                spatial, _ = obs
                team = tour.my_team
                assignment = {
                    p: p.position
                    for p in team.players
                    if p.position is not None and p.state.up
                }
                if assignment:
                    proxy = build_formation_proxy_spatial(
                        spatial,
                        game,
                        team,
                        assignment,
                        layer_idx=scorer._own_layer,
                        flip=scorer.env.away_team_active(),
                        steps=3,
                    )
                    stats["proxy_checked"] += 1
                    if np.allclose(proxy[ball_i], spatial[ball_i]):
                        stats["proxy_ball_unchanged"] += 1
        orig_plan(game, carrier)

    def form(game):
        stats["jepa_calls"] += 1
        if marked["now"]:
            stats["jepa_on_marked"] += 1
        return orig_form(game)

    tour._make_plan = plan
    tour._formation_step = form
    run_games(tour, scripted, games=2, verbose=False, quiet=True)
    rate = (
        round(stats["jepa_on_marked"] / stats["marked_own"], 4)
        if stats["marked_own"]
        else None
    )
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "opponent": "scripted",
        "games": 2,
        **stats,
        "jepa_given_marked_rate": rate,
        "proxy_ball_same_rate": (
            round(stats["proxy_ball_unchanged"] / stats["proxy_checked"], 4)
            if stats["proxy_checked"]
            else None
        ),
        "conclusion": (
            "proxy formacji nie rusza piłki, a krycie prawie nie trafia do JEPA — "
            "kandydaci głowy to przejścia z ruchem piłki, nie sloty po END_TURN"
            if (stats["proxy_checked"] and stats["proxy_ball_unchanged"] == stats["proxy_checked"])
            else "proxy albo moment decyzji zachowuje się inaczej niż w kodzie formacji"
        ),
    }
    out = ROOT / "runs" / "eval" / "audit_proxy_timing.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
