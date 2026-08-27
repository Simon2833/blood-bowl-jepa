"""Grid GATE_DELTA × min_path_prob dla formation-jepa-tour (metryka: turniej RR)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot  # noqa: E402
from mag_bb.bots.loaders import load_formation_jepa_tour  # noqa: E402
from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import build_ranking, print_ranking, run_round_robin_eval  # noqa: E402
from mag_bb.eval.bots import TOURNAMENT_BOTS  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

DEFAULT_GATES = (0.010, 0.020, 0.040)
DEFAULT_PATHS = (0.33, 0.50, 0.70)
PIN_PATH = ROOT / "runs" / "eval" / "tour_gate_config.json"


def _apply_tour_cfg(*, gate_delta: float, min_path_prob: float) -> None:
    load_formation_jepa_tour()
    FormationJepaTourBot.register_bot(
        gate_delta=gate_delta,
        min_path_prob=min_path_prob,
    )


def _tour_row(ranking: list[dict]) -> dict | None:
    for row in ranking:
        if row["bot_id"] == "formation-jepa-tour":
            return row
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=4, help="Mecze/parę w screeningu (parzyste)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "tune_tour_gate.json",
    )
    p.add_argument("--pin", type=Path, default=PIN_PATH, help="Zapis najlepszej cfg")
    args = p.parse_args()
    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    register_all()
    configs = list(product(DEFAULT_GATES, DEFAULT_PATHS))
    results: list[dict] = []

    log(f"Tune tour gate: {len(configs)} cfg × RR {args.games}g | bots={', '.join(TOURNAMENT_BOTS)}")

    for i, (gate, path_p) in enumerate(configs, 1):
        log(f"=== [{i}/{len(configs)}] gate_delta={gate} min_path_prob={path_p} ===")
        _apply_tour_cfg(gate_delta=gate, min_path_prob=path_p)
        stats, pairs = run_round_robin_eval(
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
            "gate_delta": gate,
            "min_path_prob": path_p,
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
            f"  -> place={place} PktT={row['tour_points']} SumTD={row['tour_tds_for']}"
        )

    # best: miejsce ↑, potem PktT, SumTD
    results.sort(
        key=lambda r: (
            r["place"] if r["place"] is not None else 99,
            -(r["tour_points"] or -1),
            -(r["tour_tds_for"] or -1),
        )
    )
    best = results[0]
    pin = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "gate_delta": best["gate_delta"],
        "min_path_prob": best["min_path_prob"],
        "screen_games": args.games,
        "screen_place": best["place"],
        "screen_points": best["tour_points"],
        "screen_tds_for": best["tour_tds_for"],
        "note": "Pin dla formation-jepa-tour (loaders).",
    }
    args.pin.parent.mkdir(parents=True, exist_ok=True)
    args.pin.write_text(json.dumps(pin, indent=2, ensure_ascii=False), encoding="utf-8")
    _apply_tour_cfg(gate_delta=best["gate_delta"], min_path_prob=best["min_path_prob"])

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "games_per_pair": args.games,
        "bots": list(TOURNAMENT_BOTS),
        "metric": "place then PktT then SumTD",
        "best": pin,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"BEST gate={best['gate_delta']} path={best['min_path_prob']} "
        f"place={best['place']} PktT={best['tour_points']} SumTD={best['tour_tds_for']}"
    )
    log(f"Pin -> {args.pin}")
    log(f"Zapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
