"""Dwie ósemki głowy figur kontra scripted. Pin bez zmiany.

Mecz startuje tylko, gdy figure_keep_holdout.json ma match_ok.
Dwadzieścia z drefsante tylko, gdy obie ósemki idą w tę samą stronę
i nasze punkty nie siadają.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.figure_decide import FigureDecideBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

HOLD = ROOT / "runs" / "eval" / "figure_keep_holdout.json"
OUT = ROOT / "runs" / "eval" / "figure_decide_8g.json"


def _summary(outcomes) -> dict:
    games = len(outcomes)
    wins = sum(1 for item in outcomes if item.result == "W")
    draws = sum(1 for item in outcomes if item.result == "D")
    losses = games - wins - draws
    return {
        "games": games,
        "wdl": [wins, draws, losses],
        "points": wins * 3 + draws,
        "opp_points": losses * 3 + draws,
        "td_us": round(sum(item.score_a for item in outcomes) / games, 3),
        "td_them": round(sum(item.score_b for item in outcomes) / games, 3),
    }


def _same_way(a: dict, b: dict) -> bool:
    return (a["points"] - a["opp_points"]) * (b["points"] - b["opp_points"]) > 0


def _not_flat(summary: dict) -> bool:
    return summary["td_us"] >= 0.25


def main() -> int:
    hold = json.loads(HOLD.read_text(encoding="utf-8"))
    if not hold.get("match_ok"):
        payload = {
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "match_started": False,
            "reason": "oba seedy nie trzymają znaku na drugim shardzie",
            "holdout": hold,
        }
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return 0
    series = []
    for name in ("a", "b"):
        bot = FigureDecideBot(f"figure-decide-{name}")
        outcomes = run_games(bot, make_bot("scripted"), games=8, quiet=True)
        one = _summary(outcomes)
        one["series"] = name
        one["fig_stats"] = dict(bot.fig_stats)
        series.append(one)
        print(json.dumps(one), flush=True)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "match_started": True,
        "opponent": "scripted",
        "series": series,
        "same_way": _same_way(series[0], series[1]),
        "points_held": _not_flat(series[0]) and _not_flat(series[1]),
        "drefsante_20": None,
        "pin_changed": False,
    }
    if payload["same_way"] and payload["points_held"]:
        deep = []
        for name in ("a", "b"):
            bot = FigureDecideBot(f"figure-decide-dref-{name}")
            outcomes = run_games(bot, make_bot("drefsante"), games=20, quiet=True)
            one = _summary(outcomes)
            one["series"] = name
            one["fig_stats"] = dict(bot.fig_stats)
            one["pin_threshold"] = one["td_us"] >= 0.6 and one["td_them"] <= 1.2
            deep.append(one)
            print(json.dumps(one), flush=True)
        payload["drefsante_20"] = deep
        payload["pin_changed"] = False
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("KONIEC", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
