"""Screen situational / gate wariantow formation-jepa-tour (RR, PktT+SumTD)."""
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

# Kanoniczna baza (#40/#45) + sensowne warianty
VARIANTS: list[dict] = [
    {
        "name": "baseline_pin40",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "offense_only": False,
        "require_own_bc": False,
    },
    {
        "name": "offense_only",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "offense_only": True,
        "require_own_bc": False,
    },
    {
        "name": "own_bc_only",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "offense_only": False,
        "require_own_bc": True,
    },
    {
        "name": "offense_and_bc",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "offense_only": True,
        "require_own_bc": True,
    },
    {
        "name": "higher_gate",
        "gate_delta": 0.04,
        "min_path_prob": 0.5,
        "offense_only": False,
        "require_own_bc": False,
    },
]


def _apply(cfg: dict) -> None:
    load_formation_jepa_tour()
    FormationJepaTourBot.register_bot(
        gate_delta=float(cfg["gate_delta"]),
        min_path_prob=float(cfg["min_path_prob"]),
        offense_only=bool(cfg["offense_only"]),
        require_own_bc=bool(cfg["require_own_bc"]),
    )


def _tour_row(ranking: list[dict]) -> dict | None:
    for row in ranking:
        if row["bot_id"] == "formation-jepa-tour":
            return row
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8, help="Mecze/pare w screeningu (parzyste)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "tune_tour_situational.json",
    )
    p.add_argument("--update-pin", action="store_true", help="Nadpisz pin jesli best != baseline")
    args = p.parse_args()
    if args.games % 2 != 0:
        log("Blad: --games musi byc parzyste")
        return 1

    register_all()
    results: list[dict] = []
    log(f"Situational screen: {len(VARIANTS)} cfg x RR {args.games}g")

    for i, cfg in enumerate(VARIANTS, 1):
        log(f"=== [{i}/{len(VARIANTS)}] {cfg['name']} ===")
        _apply(cfg)
        stats, _pairs = run_round_robin_eval(
            games=args.games, bots=TOURNAMENT_BOTS, quiet=args.quiet
        )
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
            "tour_td_diff": tour["td_diff"] if tour else None,
            "tour_wdl": (
                [tour["wins"], tour["draws"], tour["losses"]] if tour else None
            ),
            "ranking": ranking,
        }
        results.append(row)
        log(
            f"  -> {cfg['name']}: place={place} PktT={row['tour_points']} "
            f"SumTD={row['tour_tds_for']}"
        )

    results.sort(
        key=lambda r: (
            r["place"] if r["place"] is not None else 99,
            -(r["tour_points"] or -1),
            -(r["tour_tds_for"] or -1),
        )
    )
    best = results[0]
    baseline = next(r for r in results if r["name"] == "baseline_pin40")
    improved = (
        best["name"] != "baseline_pin40"
        and (
            (best["place"] or 99) < (baseline["place"] or 99)
            or (
                best["place"] == baseline["place"]
                and (best["tour_points"] or -1) > (baseline["tour_points"] or -1)
            )
            or (
                best["place"] == baseline["place"]
                and best["tour_points"] == baseline["tour_points"]
                and (best["tour_tds_for"] or -1) > (baseline["tour_tds_for"] or -1)
            )
        )
    )

    pin_action = "kept_baseline"
    if improved and args.update_pin:
        pin = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "gate_delta": best["gate_delta"],
            "min_path_prob": best["min_path_prob"],
            "offense_only": best["offense_only"],
            "require_own_bc": best["require_own_bc"],
            "source": f"tune_tour_situational:{best['name']}",
            "screen_games": args.games,
            "screen_place": best["place"],
            "screen_points": best["tour_points"],
            "note": "Pin po situational screen; wymaga confirm 20g.",
        }
        PIN_PATH.write_text(json.dumps(pin, indent=2, ensure_ascii=False), encoding="utf-8")
        _apply(best)
        pin_action = f"updated:{best['name']}"
    else:
        _apply(baseline)
        pin_action = "kept_baseline" if not improved else f"best={best['name']}_no_pin_update"

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "games_per_pair": args.games,
        "bots": list(TOURNAMENT_BOTS),
        "metric": "place then PktT then SumTD",
        "best": {k: best[k] for k in (
            "name", "gate_delta", "min_path_prob", "offense_only", "require_own_bc",
            "place", "tour_points", "tour_tds_for", "tour_wdl",
        )},
        "baseline": {k: baseline[k] for k in (
            "name", "place", "tour_points", "tour_tds_for", "tour_wdl",
        )},
        "improved_vs_baseline": improved,
        "pin_action": pin_action,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"BEST={best['name']} place={best['place']} PktT={best['tour_points']} "
        f"SumTD={best['tour_tds_for']} | improved={improved} | pin={pin_action}"
    )
    log(f"Zapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
