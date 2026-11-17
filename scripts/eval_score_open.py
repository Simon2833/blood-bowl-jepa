"""Wejście do endzone od p=0.5. Jedna java."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def main() -> int:
    FormationJepaTourBot.SCORE_OPEN = True
    FormationJepaTourBot.MARKER_FIRST = False
    FormationJepaTourBot.FORWARD_MARKED = False
    FormationJepaTourBot.CENSUS = False
    FormationJepaTourBot.BALL_READOUT = False
    FormationJepaTourBot.FREE_CARRIER = False
    FormationJepaTourBot.ASSIST_MARK = False
    games = 8
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": games,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "names": [getattr(tour, "name", ""), getattr(dref, "name", "")],
        "ball_stats": getattr(tour, "ball_stats", {}),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    out = ROOT / "runs" / "eval" / "score_open_8g.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
