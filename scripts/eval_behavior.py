"""Metryki zachowania (safety, zagrożenia, ryzyko przed pewnym krokiem). Pin bez zmian."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.eval.behavior import BehaviorLog  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--bot", default="formation-jepa-tour")
    parser.add_argument("--opponent", default="drefsante")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    agent = make_bot(args.bot)
    agent.behavior = BehaviorLog()
    opp = make_bot(args.opponent)
    outcomes = run_games(agent, opp, games=args.games, verbose=False, quiet=True)
    agent.behavior.finish()
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bot": args.bot,
        "opponent": args.opponent,
        "games": args.games,
        "wdl": [wins, draws, args.games - wins - draws],
        "td": round(sum(o.score_a for o in outcomes) / args.games, 3),
        "opp_td": round(sum(o.score_b for o in outcomes) / args.games, 3),
        "behavior": agent.behavior.summary(),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    name = f"behavior_{args.bot.replace('-', '')}_{args.games}g{args.tag}.json"
    out = ROOT / "runs" / "eval" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
