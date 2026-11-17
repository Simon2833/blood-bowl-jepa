"""Jedna niegrana formacja kontra drefsante. Klin i strefa zostają pinem."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from botbowl import Action, ActionType  # noqa: E402

from mag_bb.agents.formations import defense_formations, offense_formations  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def _apply(agent, which: str) -> str:
    if which == "heavy":
        agent.off_formation = offense_formations()[2]
        return "atak: ciężka flanka, obrona: strefa"
    if which == "spread":
        agent.def_formation = defense_formations()[1]
        return "atak: klin, obrona: spread"
    if which == "chevron":
        agent.def_formation = defense_formations()[2]
        return "atak: klin, obrona: chevron"
    if which == "kick":
        def _kick(self, game):
            return Action(ActionType.KICK)

        agent.coin_toss_kick_receive = _kick.__get__(agent, type(agent))
        return "zamiast odbioru: kop na początku"
    raise SystemExit(f"nieznana formacja {which}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=("heavy", "spread", "chevron", "kick"), required=True)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    agent = make_bot("formation-jepa-tour")
    label = _apply(agent, args.which)
    dref = make_bot("drefsante")
    outcomes = run_games(agent, dref, games=args.games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    games = args.games
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "which": args.which,
        "label": label,
        "games": games,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
        "bar": {"tour_td_at_least": 0.6, "dref_td_at_most": 1.2},
    }
    out = ROOT / "runs" / "eval" / f"formation_{args.which}_{games}g{args.tag}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
