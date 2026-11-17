"""Kawałki drefsante na scripted + JEPA. Seria po 20, rywal pythonowy."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.dref_piece import DrefPieceBot  # noqa: E402
from mag_bb.bots.loaders import load_formation_jepa_tour  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

TESTS = (
    ("late", "scripted"),
    ("foul", "scripted"),
    ("both", "scripted"),
    ("both", "formation-baseline"),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--mode", default="")
    parser.add_argument("--opponent", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    load_formation_jepa_tour()
    tests = TESTS
    if args.mode and args.opponent:
        tests = ((args.mode, args.opponent),)
    out = ROOT / "runs" / "eval" / f"dref_piece_{args.games}g{args.tag}.json"
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": args.games,
        "rows": [],
    }
    for index, (mode, opponent) in enumerate(tests, start=1):
        print(f"[{index}/{len(tests)}] {mode} vs {opponent}", flush=True)
        agent = DrefPieceBot(f"dref-piece-{mode}", mode=mode)
        other = make_bot(opponent)
        outcomes = run_games(
            agent,
            other,
            games=args.games,
            verbose=False,
            quiet=True,
            progress_prefix=f"{mode} vs {opponent}",
        )
        wins = sum(1 for o in outcomes if o.result == "W")
        draws = sum(1 for o in outcomes if o.result == "D")
        row = {
            "mode": mode,
            "opponent": opponent,
            "games": args.games,
            "wdl": [wins, draws, args.games - wins - draws],
            "td": round(sum(o.score_a for o in outcomes) / args.games, 3),
            "opp_td": round(sum(o.score_b for o in outcomes) / args.games, 3),
            "piece_stats": dict(agent.piece_stats),
        }
        payload["rows"].append(row)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        stats = row["piece_stats"]
        print(
            f"  td {row['td']}:{row['opp_td']} wdl {row['wdl']} "
            f"scripted {stats['scripted']} late {stats['late']} foul {stats['foul']} "
            f"formation {stats['formation']} ended {stats['ended']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
