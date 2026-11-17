"""Spis akcji scripted i drefsante w tych samych meczach. Jedna java."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


class _Tap:
    def __init__(self, inner):
        self.inner = inner
        self.counts: Counter[str] = Counter()

    def act(self, game):
        action = self.inner.act(game)
        kind = action.action_type.name
        carrier = game.get_ball_carrier()
        team = getattr(self.inner, "my_team", None)
        if carrier is None or team is None:
            side = "loose"
        elif carrier.team == team:
            side = "our_ball"
        else:
            side = "their_ball"
        self.counts[f"{side}:{kind}"] += 1
        return action

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _pack(counts: Counter[str]) -> dict[str, int]:
    return dict(sorted(counts.items()))


def main() -> int:
    scripted = _Tap(make_bot("scripted"))
    dref = _Tap(make_bot("drefsante"))
    outcomes = run_games(scripted, dref, games=8, verbose=False, quiet=True, progress_prefix="census")
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "games": 8,
        "wdl_scripted": [wins, draws, 8 - wins - draws],
        "td_scripted": round(sum(o.score_a for o in outcomes) / 8, 3),
        "td_dref": round(sum(o.score_b for o in outcomes) / 8, 3),
        "scripted": _pack(scripted.counts),
        "drefsante": _pack(dref.counts),
    }
    out = ROOT / "runs" / "eval" / "dref_action_census_8g.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
