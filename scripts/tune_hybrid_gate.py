"""Grid GATE_DELTA × min_path_prob dla formation-hybrid-jepa (RR + diagnostyka ruchów)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot  # noqa: E402
from mag_bb.bots.loaders import load_formation_hybrid_jepa  # noqa: E402
from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import build_ranking, print_ranking, run_round_robin_eval  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

DEFAULT_GATES = (0.0, 0.005, 0.010, 0.020)
DEFAULT_PATHS = (0.33, 0.50, 0.70)
PIN_PATH = ROOT / "runs" / "eval" / "hybrid_config.json"
HYBRID_BOT = "formation-hybrid-jepa"
SCREEN_BOTS = (
    "scripted",
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-tour",
    HYBRID_BOT,
)

# Faza 2: noop_gate / ujemne gate / templates_only (#53: grid 12/12 moves=0)
GATE_VARIANTS: list[dict] = [
    {
        "name": "pin40_baseline",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "noop_gate": True,
        "templates_only": False,
    },
    {
        "name": "noop_off",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "noop_gate": False,
        "templates_only": False,
    },
    {
        "name": "noop_off_path33",
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "noop_gate": False,
        "templates_only": False,
    },
    {
        "name": "gate_neg02",
        "gate_delta": -0.02,
        "min_path_prob": 0.5,
        "noop_gate": True,
        "templates_only": False,
    },
    {
        "name": "gate_neg05",
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "noop_gate": True,
        "templates_only": False,
    },
    {
        "name": "gate_neg10",
        "gate_delta": -0.10,
        "min_path_prob": 0.5,
        "noop_gate": True,
        "templates_only": False,
    },
    {
        "name": "tpl_only",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "noop_gate": True,
        "templates_only": True,
    },
    {
        "name": "tpl_noop_off",
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "noop_gate": False,
        "templates_only": True,
    },
]


def _apply_hybrid_cfg(
    *,
    gate_delta: float,
    min_path_prob: float,
    noop_gate: bool = True,
    templates_only: bool = False,
    exec_path_prob: float | None = None,
) -> None:
    pin = {
        "gate_delta": gate_delta,
        "min_path_prob": min_path_prob,
        "noop_gate": noop_gate,
        "templates_only": templates_only,
        "offense_only": True,
        "top_k": 8,
        "source": "tune_hybrid_gate",
    }
    if exec_path_prob is not None:
        pin["exec_path_prob"] = exec_path_prob
    PIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PIN_PATH.write_text(json.dumps(pin, indent=2, ensure_ascii=False), encoding="utf-8")
    load_formation_hybrid_jepa()
    FormationHybridJepaBot.reset_source_stats()


def _hybrid_row(ranking: list[dict]) -> dict | None:
    for row in ranking:
        if row["bot_id"] == HYBRID_BOT:
            return row
    return None


def _sort_key(row: dict) -> tuple:
    moves = row.get("moves_executed") or 0
    place = row.get("place") if row.get("place") is not None else 99
    pts = row.get("hybrid_points") or -1
    return (0 if moves > 0 else 1, place, -pts, -moves)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=4, help="Mecze/parę w screeningu (parzyste)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "tune_hybrid_gate.json",
    )
    p.add_argument("--pin", type=Path, default=PIN_PATH, help="Zapis najlepszej cfg")
    p.add_argument(
        "--gates",
        type=float,
        nargs="*",
        default=list(DEFAULT_GATES),
        help=f"Wartości gate_delta (domyślnie {DEFAULT_GATES})",
    )
    p.add_argument(
        "--paths",
        type=float,
        nargs="*",
        default=list(DEFAULT_PATHS),
        help=f"Wartości min_path_prob (domyślnie {DEFAULT_PATHS})",
    )
    p.add_argument(
        "--no-pin",
        action="store_true",
        help="Nie nadpisuj hybrid_config.json",
    )
    p.add_argument(
        "--variants",
        action="store_true",
        help="Faza 2: noop_gate / ujemne gate / templates_only",
    )
    args = p.parse_args()
    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    register_all()
    results: list[dict] = []

    if args.variants:
        configs = GATE_VARIANTS
        log(
            f"Tune hybrid variants: {len(configs)} cfg × RR {args.games}g | "
            f"bots={', '.join(SCREEN_BOTS)}"
        )
        for i, cfg in enumerate(configs, 1):
            name = cfg["name"]
            gate = float(cfg["gate_delta"])
            path_p = float(cfg["min_path_prob"])
            noop = bool(cfg.get("noop_gate", True))
            tpl = bool(cfg.get("templates_only", False))
            log(
                f"=== [{i}/{len(configs)}] {name} gate={gate} path={path_p} "
                f"noop={noop} tpl_only={tpl} ==="
            )
            _apply_hybrid_cfg(
                gate_delta=gate,
                min_path_prob=path_p,
                noop_gate=noop,
                templates_only=tpl,
            )
            stats, _pairs = run_round_robin_eval(
                games=args.games, bots=SCREEN_BOTS, quiet=args.quiet
            )
            ranking = build_ranking(stats)
            print_ranking(stats)
            hybrid = _hybrid_row(ranking)
            diag = FormationHybridJepaBot.get_source_stats()
            place = next(
                (j for j, r in enumerate(ranking, 1) if r["bot_id"] == HYBRID_BOT),
                None,
            )
            row = {
                "name": name,
                "gate_delta": gate,
                "min_path_prob": path_p,
                "noop_gate": noop,
                "templates_only": tpl,
                "place": place,
                "hybrid_points": hybrid["points"] if hybrid else None,
                "hybrid_tds_for": hybrid["tds_for"] if hybrid else None,
                "hybrid_td_diff": hybrid["td_diff"] if hybrid else None,
                "hybrid_wdl": (
                    [hybrid["wins"], hybrid["draws"], hybrid["losses"]] if hybrid else None
                ),
                "moves_executed": diag.get("moves_executed", 0),
                "gate_skips": diag.get("gate_skips", 0),
                "picks": diag.get("picks", 0),
                "gate_skip_rate": diag.get("gate_skip_rate", 0.0),
                "pct_template": diag.get("pct_template", 0.0),
                "pct_generated": diag.get("pct_generated", 0.0),
                "ranking": ranking,
            }
            results.append(row)
            log(
                f"  -> place={place} PktT={row['hybrid_points']} "
                f"moves={row['moves_executed']} gate_skip={row['gate_skip_rate']}%"
            )
    else:
        configs = list(product(args.gates, args.paths))
        log(
            f"Tune hybrid gate: {len(configs)} cfg × RR {args.games}g | "
            f"bots={', '.join(SCREEN_BOTS)}"
        )
        for i, (gate, path_p) in enumerate(configs, 1):
            log(f"=== [{i}/{len(configs)}] gate_delta={gate} min_path_prob={path_p} ===")
            _apply_hybrid_cfg(gate_delta=gate, min_path_prob=path_p)
            stats, _pairs = run_round_robin_eval(
                games=args.games, bots=SCREEN_BOTS, quiet=args.quiet
            )
            ranking = build_ranking(stats)
            print_ranking(stats)
            hybrid = _hybrid_row(ranking)
            diag = FormationHybridJepaBot.get_source_stats()
            place = next(
                (j for j, r in enumerate(ranking, 1) if r["bot_id"] == HYBRID_BOT),
                None,
            )
            row = {
                "gate_delta": gate,
                "min_path_prob": path_p,
                "noop_gate": True,
                "templates_only": False,
                "place": place,
                "hybrid_points": hybrid["points"] if hybrid else None,
                "hybrid_tds_for": hybrid["tds_for"] if hybrid else None,
                "hybrid_td_diff": hybrid["td_diff"] if hybrid else None,
                "hybrid_wdl": (
                    [hybrid["wins"], hybrid["draws"], hybrid["losses"]] if hybrid else None
                ),
                "moves_executed": diag.get("moves_executed", 0),
                "gate_skips": diag.get("gate_skips", 0),
                "picks": diag.get("picks", 0),
                "gate_skip_rate": diag.get("gate_skip_rate", 0.0),
                "pct_template": diag.get("pct_template", 0.0),
                "pct_generated": diag.get("pct_generated", 0.0),
                "ranking": ranking,
            }
            results.append(row)
            log(
                f"  -> place={place} PktT={row['hybrid_points']} "
                f"moves={row['moves_executed']} gate_skip={row['gate_skip_rate']}%"
            )

    results.sort(key=_sort_key)
    best = results[0]
    with_moves = [r for r in results if (r.get("moves_executed") or 0) > 0]

    pin = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "gate_delta": best["gate_delta"],
        "min_path_prob": best["min_path_prob"],
        "noop_gate": best.get("noop_gate", True),
        "templates_only": best.get("templates_only", False),
        "offense_only": True,
        "top_k": 8,
        "max_avg_dist": 8.0,
        "pick_mode": "tie_break",
        "screen_games": args.games,
        "screen_place": best["place"],
        "screen_points": best["hybrid_points"],
        "screen_tds_for": best["hybrid_tds_for"],
        "moves_executed": best["moves_executed"],
        "gate_skip_rate": best["gate_skip_rate"],
        "variant_name": best.get("name"),
        "source": f"tune_hybrid_gate ({args.out.name})",
        "note": (
            "Unified pool: 6 MimicBot templates + generate_assignments(). "
            "Best: moves>0 first, then place, PktT."
        ),
    }
    if not args.no_pin:
        args.pin.parent.mkdir(parents=True, exist_ok=True)
        args.pin.write_text(json.dumps(pin, indent=2, ensure_ascii=False), encoding="utf-8")
        _apply_hybrid_cfg(
            gate_delta=best["gate_delta"],
            min_path_prob=best["min_path_prob"],
            noop_gate=bool(best.get("noop_gate", True)),
            templates_only=bool(best.get("templates_only", False)),
        )

    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "games_per_pair": args.games,
        "bots": list(SCREEN_BOTS),
        "mode": "variants" if args.variants else "grid",
        "metric": "moves_executed>0, then place, PktT, moves",
        "configs_with_moves": len(with_moves),
        "best": pin,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"BEST gate={best['gate_delta']} path={best['min_path_prob']} "
        f"place={best['place']} PktT={best['hybrid_points']} "
        f"moves={best['moves_executed']} gate_skip={best['gate_skip_rate']}%"
    )
    if with_moves:
        log(f"  ({len(with_moves)}/{len(results)} cfg z moves>0)")
    else:
        log("  UWAGA: żadna cfg nie wykonała ruchów formacji — rozważ niższe gate lub wyłączenie noop_gate")
    if not args.no_pin:
        log(f"Pin -> {args.pin}")
    log(f"Zapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
