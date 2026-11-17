"""Ekran tour z planem piłki kontra drefsante. Jedna instancja Javy na serię."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "ball_plan_vs_dref_8g.json",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(
        tour,
        dref,
        games=args.games,
        verbose=False,
        quiet=True,
    )
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    losses = args.games - wins - draws
    td_tour = sum(o.score_a for o in outcomes) / args.games
    td_dref = sum(o.score_b for o in outcomes) / args.games
    stats = getattr(tour, "ball_stats", {})
    deltas = [float(x) for x in getattr(tour, "goal_deltas", [])]
    probs = [float(x) for x in getattr(tour, "escape_probs", [])]
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": args.games,
        "tour_wdl": [wins, draws, losses],
        "tour_td": round(td_tour, 3),
        "dref_td": round(td_dref, 3),
        "names": [getattr(tour, "name", ""), getattr(dref, "name", "")],
        "ball_stats": stats,
        "goal_delta_n": len(deltas),
        "goal_delta_mean": round(sum(deltas) / len(deltas), 5) if deltas else None,
        "goal_delta_pos": sum(1 for d in deltas if d > 0),
        "escape_prob_n": len(probs),
        "escape_prob_mean": round(sum(probs) / len(probs), 4) if probs else None,
        "escape_prob_ge_094": sum(1 for p in probs if p >= 0.94),
        "escape_prob_ge_055": sum(1 for p in probs if p >= 0.55),
        "escape_prob_ge_070": sum(1 for p in probs if p >= 0.70),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
        "bar": {"tour_td_at_least": 0.6, "dref_td_at_most": 1.2, "note": "próg z 20 gier"},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
