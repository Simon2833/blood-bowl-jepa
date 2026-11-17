"""Jedna flaga na serię: zasłona, podanie, asysta, kop, linia. Jedna java."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

MODES = {
    "screen": "SCREEN_LANE",
    "pass": "PASS_OPEN",
    "assist": "ASSIST_DICE",
    "kick": "KICK_CORNER",
    "line": "LINE_OFFENSE",
    "cage": "CAGE_BLITZ",
    "deep": "DEEP_WALL",
}
FLAGS = (
    "SCREEN_LANE",
    "PASS_OPEN",
    "ASSIST_DICE",
    "KICK_CORNER",
    "LINE_OFFENSE",
    "CAGE_BLITZ",
    "DEEP_WALL",
    "MARKER_FIRST",
    "FORWARD_MARKED",
    "CENSUS",
    "BALL_READOUT",
    "FREE_CARRIER",
    "ASSIST_MARK",
    "SCORE_OPEN",
    "WIDE_RUN",
    "WALL_DEF",
    "BALL_PLAN",
    "HANDOFF_OPEN",
    "MARK_OPP",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=sorted(MODES))
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    for name in FLAGS:
        setattr(FormationJepaTourBot, name, False)
    setattr(FormationJepaTourBot, MODES[args.mode], True)
    games = args.games
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "games": games,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "names": [getattr(tour, "name", ""), getattr(dref, "name", "")],
        "ball_stats": getattr(tour, "ball_stats", {}),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    out = ROOT / "runs" / "eval" / f"{args.mode}_option_{games}g{args.tag}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
