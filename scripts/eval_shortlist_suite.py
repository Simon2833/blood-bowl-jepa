"""Krótka lista kontra boty pythonowe. Seria po 20 gier, kilka trybów menu.

Drefsante tu nie wchodzi. Każdy wiersz to osobny test: inny rywal albo inny
wybór z tych samych czterech akcji. Plan scripted nadal nie jest wołany.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.shortlist import ShortlistBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

# Głowa na pełnym menu, przeciw botom, które ta baza ma najpierw pobić.
HEAD_OPPONENTS = (
    "scripted",
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-tour",
    "random",
)

# To samo menu, sam scripted, inny sposób wyboru akcji.
MODES_VS_SCRIPTED = (
    "menu",
    "score",
    "handoff",
    "step",
    "blitz",
    "head-score",
    "head-handoff",
    "head-step",
    "head-blitz",
)


def _row(mode: str, opponent: str, games: int, outcomes, agent: ShortlistBot) -> dict:
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    return {
        "mode": mode,
        "opponent": opponent,
        "games": games,
        "wdl": [wins, draws, games - wins - draws],
        "td": round(sum(o.score_a for o in outcomes) / games, 3),
        "opp_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "list_stats": dict(agent.list_stats),
    }


def _play(mode: str, opponent: str, games: int) -> dict:
    agent = ShortlistBot(f"shortlist-{mode}", mode=mode)
    other = make_bot(opponent)
    outcomes = run_games(
        agent,
        other,
        games=games,
        verbose=False,
        quiet=True,
        progress_prefix=f"{mode} vs {opponent}",
    )
    return _row(mode, opponent, games, outcomes, agent)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=20)
    args = parser.parse_args()
    tests = [("head", name) for name in HEAD_OPPONENTS]
    tests += [(mode, "scripted") for mode in MODES_VS_SCRIPTED]
    out = ROOT / "runs" / "eval" / f"shortlist_suite_{args.games}g.json"
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": args.games,
        "rows": [],
    }
    for index, (mode, opponent) in enumerate(tests, start=1):
        print(f"[{index}/{len(tests)}] {mode} vs {opponent}", flush=True)
        row = _play(mode, opponent, args.games)
        payload["rows"].append(row)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        stats = row["list_stats"]
        print(
            f"  td {row['td']}:{row['opp_td']} wdl {row['wdl']} "
            f"taken {stats['taken']} ended {stats['ended']} "
            f"score {stats['score']} handoff {stats['handoff']} "
            f"step {stats['step']} blitz {stats['blitz']}",
            flush=True,
        )
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
