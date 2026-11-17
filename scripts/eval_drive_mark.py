"""Kiedy nosiciel tour dostaje pierwszą strefę przeciwko drefsante."""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def parse_args():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "drive_mark_8g.json",
    )
    return p.parse_args()


def _drives(rows: list[dict]) -> list[dict]:
    out = []
    for match in sorted({r["match"] for r in rows}):
        offense = [r for r in rows if r["match"] == match and r["own_ball"]]
        if not offense:
            out.append({"match": match, "offense_turns": 0})
            continue
        marked = [r for r in offense if (r["carrier_tz"] or 0) > 0]
        first = marked[0] if marked else None
        free = [
            r
            for r in offense
            if first is None or (r["half"], r["turn"]) < (first["half"], first["turn"])
        ]
        out.append(
            {
                "match": match,
                "offense_turns": len(offense),
                "free_turns": len(free),
                "first_mark_half": None if first is None else first["half"],
                "first_mark_turn": None if first is None else first["turn"],
                "open_at_mark": None if first is None else first["open_own"],
                "dist_at_mark": None if first is None else first["carrier_dist"],
                "tz_at_mark": None if first is None else first["carrier_tz"],
                "open_while_free": [r["open_own"] for r in free],
            }
        )
    return out


def main() -> int:
    args = parse_args()
    tour = make_bot("formation-jepa-tour")
    tour.drive_rows = []
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=args.games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    drives = _drives(tour.drive_rows)
    marked = [d for d in drives if d.get("first_mark_turn") is not None]
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": args.games,
        "tour_wdl": [wins, draws, args.games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / args.games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / args.games, 3),
        "names": [getattr(tour, "name", ""), getattr(dref, "name", "")],
        "drives_with_ball": len([d for d in drives if d["offense_turns"]]),
        "marked_drives": len(marked),
        "first_mark_turn": dict(Counter(d["first_mark_turn"] for d in marked)),
        "free_turns_before_mark": dict(Counter(d["free_turns"] for d in marked)),
        "open_at_mark": dict(Counter(d["open_at_mark"] for d in marked)),
        "dist_at_mark": dict(Counter(d["dist_at_mark"] for d in marked)),
        "drives": drives,
        "rows": tour.drive_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
