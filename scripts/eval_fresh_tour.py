"""Świeża predykcja formacji kontra drefsante. Jedna java. Pin nietknięty."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.fresh_tour import FreshTourBot  # noqa: E402
from mag_bb.bots.loaders import load_formation_jepa_tour  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    load_formation_jepa_tour()
    agent = FreshTourBot("fresh-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(agent, dref, games=args.games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": args.games,
        "wdl": [wins, draws, args.games - wins - draws],
        "td": round(sum(o.score_a for o in outcomes) / args.games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / args.games, 3),
        "fresh_stats": agent._scorer.fresh_stats,
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    out = ROOT / "runs" / "eval" / f"fresh_tour_{args.games}g{args.tag}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
