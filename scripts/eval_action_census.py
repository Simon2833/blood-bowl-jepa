"""Spis akcji, gdy nasz nosiciel jest w strefie. Jedna java, plan bez zmiany."""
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


def _mean(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return round(sum(int(row[key]) for row in rows) / len(rows), 3)


def _turns(rows: list[dict], key: str) -> int:
    return sum(1 for row in rows if int(row[key]) > 0)


def main() -> int:
    FormationJepaTourBot.CENSUS = True
    FormationJepaTourBot.BALL_READOUT = False
    FormationJepaTourBot.FREE_CARRIER = False
    FormationJepaTourBot.ASSIST_MARK = False
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    games = 8
    outcomes = run_games(tour, dref, games=games, verbose=False, quiet=True)
    rows = list(getattr(tour, "census_rows", []))
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    scripted: dict[str, int] = {}
    for row in rows:
        scripted[row["scripted"]] = scripted.get(row["scripted"], 0) + 1
    end_turn = [row for row in rows if row["scripted"] == "END_TURN"]
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": games,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "marked_turns": len(rows),
        "scripted": scripted,
        "turns_with_block_players": _turns(rows, "n_block"),
        "turns_with_move_players": _turns(rows, "n_move"),
        "turns_with_blitz_players": _turns(rows, "n_blitz"),
        "turns_with_handoff": _turns(rows, "n_handoff"),
        "turns_with_any_block": _turns(rows, "blocks"),
        "turns_block_up94": _turns(rows, "up94"),
        "turns_block_up50": _turns(rows, "up50"),
        "turns_block_down50": _turns(rows, "down50"),
        "turns_block_on_marker": _turns(rows, "on_marker"),
        "turns_marker_down50": _turns(rows, "marker_down50"),
        "turns_path_closer25": _turns(rows, "closer25"),
        "turns_path_closer50": _turns(rows, "closer50"),
        "mean_blocks": _mean(rows, "blocks"),
        "mean_down50": _mean(rows, "down50"),
        "mean_on_marker": _mean(rows, "on_marker"),
        "end_turn_n": len(end_turn),
        "end_turn_with_down50": _turns(end_turn, "down50"),
        "end_turn_with_marker": _turns(end_turn, "on_marker"),
        "end_turn_with_closer25": _turns(end_turn, "closer25"),
        "rows": rows,
    }
    out = ROOT / "runs" / "eval" / "action_census_8g.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
