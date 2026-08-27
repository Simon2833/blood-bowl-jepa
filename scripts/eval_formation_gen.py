"""Ewaluacja formation-gen / formation-gen-jepa (+ baseline) vs scripted."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_gen import FormationGenBot  # noqa: E402
from mag_bb.agents.formation_gen_jepa import FormationGenJepaBot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402


def _points(w: int, d: int) -> int:
    return 3 * w + d


def _eval(agent_id: str, games: int, quiet: bool) -> dict:
    if agent_id == "formation-gen":
        FormationGenBot.reset_diagnostics()
    elif agent_id == "formation-gen-jepa":
        FormationGenJepaBot.reset_diagnostics()

    agent = make_bot(agent_id)
    scripted = make_bot("scripted")
    s = run_matchup(agent, scripted, games=games, quiet=quiet)

    last = None
    agg = None
    if agent_id == "formation-gen":
        last = FormationGenBot.LAST_FILTER_STATS
        agg = FormationGenBot.AGG_FILTER_STATS
    elif agent_id == "formation-gen-jepa":
        last = FormationGenJepaBot.LAST_FILTER_STATS
        agg = FormationGenJepaBot.AGG_FILTER_STATS

    return {
        "agent": agent_id,
        "opponent": "scripted",
        "games": games,
        "wins": s.home_wins,
        "draws": s.draws,
        "losses": s.away_wins,
        "points": _points(s.home_wins, s.draws),
        "opp_points": _points(s.away_wins, s.draws),
        "td_diff": round(s.home_tds - s.away_tds, 3),
        "last_filter_stats": last.to_dict() if last is not None else None,
        "agg_filter_stats": agg.to_dict() if agg is not None else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--smoke", type=int, default=0, help="Smoke N meczy przed pairwise (0=pomin)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--bots",
        nargs="*",
        default=["formation-gen", "formation-gen-jepa", "formation-baseline"],
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "formation_gen_v2.json",
    )
    args = p.parse_args()

    results: list[dict] = []

    if args.smoke > 0:
        print(f"=== Smoke {args.smoke}g ===")
        for bid in args.bots:
            if bid == "formation-baseline":
                continue
            row = _eval(bid, args.smoke, args.quiet)
            results.append({**row, "phase": "smoke"})
            print(
                f"  {bid}: {row['points']}:{row['opp_points']}  "
                f"WDL={row['wins']}/{row['draws']}/{row['losses']}  "
                f"agg={row['agg_filter_stats']}"
            )

    print(f"\n=== Pairwise {args.games}g vs scripted ===")
    for bid in args.bots:
        row = _eval(bid, args.games, args.quiet)
        results.append({**row, "phase": "pairwise"})
        print(
            f"  {bid}: {row['points']}:{row['opp_points']}  "
            f"WDL={row['wins']}/{row['draws']}/{row['losses']}  "
            f"agg={row['agg_filter_stats']}"
        )

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "v5 tryb B: score vs noop; exec tylko gdy lepsze; path_prob=0.9; max_moves=1; no MimicBot templates",
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
