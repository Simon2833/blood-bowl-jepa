"""JEPA wartości tury kontra drefsante. Jedna java. Jeden tryb na uruchomienie."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.jepa_decide import JepaDecideBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--tag", default="")
    parser.add_argument("--mode", choices=("all", "end"), default="all")
    args = parser.parse_args()
    JepaDecideBot.MODE = args.mode
    games = args.games
    agent = make_bot("jepa-decide")
    dref = make_bot("drefsante")
    outcomes = run_games(agent, dref, games=games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    stats = getattr(agent, "ball_stats", {})
    taken = sum(int(stats.get(k, 0)) for k in ("score", "pass", "move", "blitz", "block", "open"))
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "games": games,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "names": [getattr(agent, "name", ""), getattr(dref, "name", "")],
        "ball_stats": stats,
        "taken": taken,
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
        "bar": {"tour_td_at_least": 0.6, "dref_td_at_most": 1.2},
    }
    out = ROOT / "runs" / "eval" / f"jepa_decide_{games}g{args.tag}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
