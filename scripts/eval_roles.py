"""formation-jepa-roles kontra rywala. Flagi da się zdjąć pojedynczo (--off)."""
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

FLAGS = (
    "SAFETY",
    "MARK_THREATS",
    "OUTLETS",
    "SAFE_FIRST",
    "CARRIER_SAFE",
    "LOOSE_SECURE",
    "PRESS_LOOSE",
    "DANGER_HEAD",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--opponent", default="drefsante")
    parser.add_argument("--off", default="", help="Lista flag po przecinku, np. SAFETY,OUTLETS")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    agent = make_bot("formation-jepa-roles")
    agent.behavior = BehaviorLog()
    disabled = []
    for name in args.off.split(","):
        name = name.strip()
        if not name:
            continue
        if name not in FLAGS:
            print(f"nieznana flaga {name}", flush=True)
            return 1
        setattr(agent, name, False)
        if name == "DANGER_HEAD":
            agent._danger = None
        disabled.append(name)
    opp = make_bot(args.opponent)
    outcomes = run_games(agent, opp, games=args.games, verbose=False, quiet=True)
    agent.behavior.finish()
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bot": "formation-jepa-roles",
        "opponent": args.opponent,
        "games": args.games,
        "off": disabled,
        "wdl": [wins, draws, args.games - wins - draws],
        "td": round(sum(o.score_a for o in outcomes) / args.games, 3),
        "opp_td": round(sum(o.score_b for o in outcomes) / args.games, 3),
        "role_stats": agent.role_stats,
        "behavior": agent.behavior.summary(),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    suffix = args.tag or ("_off_" + "_".join(disabled) if disabled else "")
    name = f"roles_{args.opponent}_{args.games}g{suffix}.json"
    out = ROOT / "runs" / "eval" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
