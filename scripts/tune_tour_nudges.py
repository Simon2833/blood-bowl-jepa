"""A/B: pin offense_only vs + template nudges (RR PktT+SumTD)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot  # noqa: E402
from mag_bb.bots.loaders import load_formation_jepa_tour  # noqa: E402
from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import build_ranking, print_ranking, run_round_robin_eval  # noqa: E402
from mag_bb.eval.bots import TOURNAMENT_BOTS  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

PIN_PATH = ROOT / "runs" / "eval" / "tour_gate_config.json"

VARIANTS = [
    {
        "name": "offense_only",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "offense_only": True,
        "require_own_bc": False,
        "use_nudges": False,
    },
    {
        "name": "offense_only_nudges",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "offense_only": True,
        "require_own_bc": False,
        "use_nudges": True,
    },
]


def _apply(cfg: dict) -> None:
    load_formation_jepa_tour()
    FormationJepaTourBot.register_bot(
        gate_delta=float(cfg["gate_delta"]),
        min_path_prob=float(cfg["min_path_prob"]),
        offense_only=bool(cfg["offense_only"]),
        require_own_bc=bool(cfg["require_own_bc"]),
        use_nudges=bool(cfg["use_nudges"]),
    )


def _tour_row(ranking: list[dict]) -> dict | None:
    for row in ranking:
        if row["bot_id"] == "formation-jepa-tour":
            return row
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval" / "tune_tour_nudges.json")
    p.add_argument("--update-pin", action="store_true")
    args = p.parse_args()
    if args.games % 2 != 0:
        log("Blad: --games musi byc parzyste")
        return 1

    register_all()
    results: list[dict] = []
    for i, cfg in enumerate(VARIANTS, 1):
        log(f"=== [{i}/{len(VARIANTS)}] {cfg['name']} ===")
        _apply(cfg)
        stats, _ = run_round_robin_eval(games=args.games, bots=TOURNAMENT_BOTS, quiet=args.quiet)
        ranking = build_ranking(stats)
        print_ranking(stats)
        tour = _tour_row(ranking)
        place = next(
            (j for j, r in enumerate(ranking, 1) if r["bot_id"] == "formation-jepa-tour"),
            None,
        )
        row = {
            **cfg,
            "place": place,
            "tour_points": tour["points"] if tour else None,
            "tour_tds_for": tour["tds_for"] if tour else None,
            "tour_wdl": ([tour["wins"], tour["draws"], tour["losses"]] if tour else None),
            "ranking": ranking,
        }
        results.append(row)
        log(f"  -> {cfg['name']}: place={place} PktT={row['tour_points']} SumTD={row['tour_tds_for']}")

    base = next(r for r in results if r["name"] == "offense_only")
    nud = next(r for r in results if r["name"] == "offense_only_nudges")
    improved = (nud["place"] or 99) < (base["place"] or 99) or (
        nud["place"] == base["place"]
        and (nud["tour_points"] or -1) > (base["tour_points"] or -1)
    ) or (
        nud["place"] == base["place"]
        and nud["tour_points"] == base["tour_points"]
        and (nud["tour_tds_for"] or -1) > (base["tour_tds_for"] or -1)
    )

    pin_action = "kept"
    if improved and args.update_pin:
        pin = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "gate_delta": 0.02,
            "min_path_prob": 0.5,
            "offense_only": True,
            "require_own_bc": False,
            "use_nudges": True,
            "source": "tune_tour_nudges",
            "screen_games": args.games,
            "screen_place": nud["place"],
            "screen_points": nud["tour_points"],
            "note": "Pin z nudges; wymaga confirm 20g.",
        }
        PIN_PATH.write_text(json.dumps(pin, indent=2, ensure_ascii=False), encoding="utf-8")
        _apply(nud)
        pin_action = "updated_nudges"
    else:
        _apply(base)
        pin_action = "kept_offense_only"

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "games_per_pair": args.games,
        "improved": improved,
        "pin_action": pin_action,
        "baseline": {k: base[k] for k in ("name", "place", "tour_points", "tour_tds_for", "tour_wdl")},
        "nudges": {k: nud[k] for k in ("name", "place", "tour_points", "tour_tds_for", "tour_wdl")},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"improved={improved} pin={pin_action} | Zapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
