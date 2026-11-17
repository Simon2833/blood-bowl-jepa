"""Hybrid v2 sweep: top_k, pick_mode, exec_path, force execution — RR 8g + diagnostyka."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot  # noqa: E402
from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import build_ranking, print_ranking, run_round_robin_eval  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

HYBRID_BOT = "formation-hybrid-jepa"
PIN_PATH = ROOT / "runs" / "eval" / "hybrid_config.json"
SCREEN_BOTS = (
    "scripted",
    "formation-baseline",
    "formation-jepa-tour",
    HYBRID_BOT,
    "drefsante",
)

SWEEP_VARIANTS: list[dict] = [
    {
        "name": "pin_baseline",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": 0.02,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.5,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "force_noop_off",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "force_exec_lo",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 2,
        "templates_only": False,
    },
    {
        "name": "force_exec_hi",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.9,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "gate_neg02",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.02,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.5,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "gate_neg05",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.5,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "gate_neg08",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.08,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.5,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "gate_neg10",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.10,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.5,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "exec_split_33",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "exec_split_33_lo",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "topk_3",
        "top_k": 3,
        "pick_mode": "tie_break",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "topk_16",
        "top_k": 16,
        "pick_mode": "tie_break",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "pick_jepa_max",
        "top_k": 8,
        "pick_mode": "jepa_max",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "pick_blend",
        "top_k": 8,
        "pick_mode": "blend",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "blend_weight": 0.75,
    },
    {
        "name": "tpl_only_force",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": False,
        "gate_delta": 0.02,
        "min_path_prob": 0.33,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": True,
    },
    {
        "name": "gen_only_force",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "generated_only": True,
    },
    {
        "name": "tpl_bias_02",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "template_bias": 0.02,
    },
    {
        "name": "tpl_bias_05",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "template_bias": 0.05,
    },
    {
        "name": "tpl_bias_10",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "template_bias": 0.10,
    },
    {
        "name": "gate_tpl_neg10_gen_neg05",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "gate_delta_template": -0.10,
        "gate_delta_generated": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "gate_tpl_neg05_gen_neg10",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "gate_delta_template": -0.05,
        "gate_delta_generated": -0.10,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "tpl_nudges",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "with_template_nudges": True,
        "nudge_step": 1,
        "nudge_max_movers": 2,
    },
    {
        "name": "exec_split_pick_jepa_max",
        "top_k": 8,
        "pick_mode": "jepa_max",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "jepa_max_tpl_bias_02",
        "top_k": 8,
        "pick_mode": "jepa_max",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "template_bias": 0.02,
    },
    {
        "name": "jepa_max_tpl_bias_05",
        "top_k": 8,
        "pick_mode": "jepa_max",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "template_bias": 0.05,
    },
    {
        "name": "jepa_max_tplquota2_guard",
        "top_k": 8,
        "pick_mode": "jepa_max",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "min_templates_in_top_k": 2,
        "min_path_prob_template": 0.33,
        "guard_weak_generated": True,
    },
    {
        "name": "exec_split_pick_blend",
        "top_k": 8,
        "pick_mode": "blend",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "blend_weight": 0.75,
    },
    {
        "name": "exec_path_25",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.25,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "exec_path_50",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.50,
        "max_formation_moves": 1,
        "templates_only": False,
    },
    {
        "name": "exec_fallback",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 1,
        "templates_only": False,
        "exec_fallback": True,
    },
    {
        "name": "exec_fallback_moves2",
        "top_k": 8,
        "pick_mode": "tie_break",
        "noop_gate": True,
        "gate_delta": -0.05,
        "min_path_prob": 0.5,
        "exec_path_prob": 0.33,
        "max_formation_moves": 2,
        "templates_only": False,
        "exec_fallback": True,
    },
]


def apply_variant(name: str) -> dict:
    """Zastosuj wariant sweepu (pin + register_bot)."""
    cfg = next((v for v in SWEEP_VARIANTS if v["name"] == name), None)
    if cfg is None:
        known = ", ".join(v["name"] for v in SWEEP_VARIANTS)
        raise ValueError(f"Nieznany wariant '{name}'. Dostępne: {known}")
    _apply_cfg(cfg)
    return cfg


def _write_hybrid_pin(cfg: dict) -> None:
    """make_bot() woła load_formation_hybrid_jepa() — pin musi odzwierciedlać wariant."""
    pin = {
        "gate_delta": float(cfg["gate_delta"]),
        "min_path_prob": float(cfg["min_path_prob"]),
        "exec_path_prob": float(cfg["exec_path_prob"]),
        "noop_gate": bool(cfg["noop_gate"]),
        "templates_only": bool(cfg.get("templates_only", False)),
        "generated_only": bool(cfg.get("generated_only", False)),
        "offense_only": True,
        "top_k": int(cfg["top_k"]),
        "pick_mode": str(cfg["pick_mode"]),
        "blend_weight": float(cfg.get("blend_weight", 0.75)),
        "max_formation_moves": int(cfg["max_formation_moves"]),
        "source": f"tune_hybrid_sweep:{cfg['name']}",
    }
    if cfg.get("gate_delta_template") is not None:
        pin["gate_delta_template"] = float(cfg["gate_delta_template"])
    if cfg.get("gate_delta_generated") is not None:
        pin["gate_delta_generated"] = float(cfg["gate_delta_generated"])
    if cfg.get("template_bias") is not None:
        pin["template_bias"] = float(cfg["template_bias"])
    if cfg.get("min_templates_in_top_k") is not None:
        pin["min_templates_in_top_k"] = int(cfg["min_templates_in_top_k"])
    if cfg.get("min_path_prob_template") is not None:
        pin["min_path_prob_template"] = float(cfg["min_path_prob_template"])
    if cfg.get("guard_weak_generated"):
        pin["guard_weak_generated"] = True
    if cfg.get("with_template_nudges"):
        pin["with_template_nudges"] = True
        pin["nudge_step"] = int(cfg.get("nudge_step", 1))
        pin["nudge_max_movers"] = int(cfg.get("nudge_max_movers", 2))
    if cfg.get("exec_fallback"):
        pin["exec_fallback"] = True
    PIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PIN_PATH.write_text(json.dumps(pin, indent=2, ensure_ascii=False), encoding="utf-8")


def _apply_cfg(cfg: dict) -> None:
    _write_hybrid_pin(cfg)
    ckpt = resolve_jepa_checkpoint(pin="scripted")
    FormationHybridJepaBot.register_bot(
        ckpt,
        top_k=int(cfg["top_k"]),
        gate_delta=float(cfg["gate_delta"]),
        pick_mode=str(cfg["pick_mode"]),
        blend_weight=float(cfg.get("blend_weight", 0.75)),
        max_formation_moves=int(cfg["max_formation_moves"]),
        min_path_prob=float(cfg["min_path_prob"]),
        exec_path_prob=float(cfg["exec_path_prob"]),
        noop_gate=bool(cfg["noop_gate"]),
        offense_only=True,
        templates_only=bool(cfg.get("templates_only", False)),
        generated_only=bool(cfg.get("generated_only", False)),
        with_template_nudges=bool(cfg.get("with_template_nudges", False)),
        nudge_step=int(cfg.get("nudge_step", 1)),
        nudge_max_movers=int(cfg.get("nudge_max_movers", 2)),
        exec_fallback=bool(cfg.get("exec_fallback", False)),
        gate_delta_template=cfg.get("gate_delta_template"),
        gate_delta_generated=cfg.get("gate_delta_generated"),
        template_bias=float(cfg.get("template_bias", 0.0)),
        min_templates_in_top_k=int(cfg.get("min_templates_in_top_k", 0)),
        min_path_prob_template=cfg.get("min_path_prob_template"),
        guard_weak_generated=bool(cfg.get("guard_weak_generated", False)),
    )
    FormationHybridJepaBot.reset_source_stats()


def _hybrid_row(ranking: list[dict]) -> dict | None:
    for row in ranking:
        if row["bot_id"] == HYBRID_BOT:
            return row
    return None


def _sort_key_moves(row: dict) -> tuple:
    return (
        -(row.get("moves_executed") or 0),
        row.get("place") if row.get("place") is not None else 99,
        -(row.get("hybrid_points") or -1),
    )


def _sort_key_pkt(row: dict) -> tuple:
    place = row.get("place") if row.get("place") is not None else 99
    return (
        place,
        -(row.get("hybrid_points") or -1),
        -(row.get("moves_executed") or 0),
    )


def _sort_key(row: dict, metric: str) -> tuple:
    if metric == "pkt":
        return _sort_key_pkt(row)
    return _sort_key_moves(row)


def _metric_label(metric: str) -> str:
    if metric == "pkt":
        return "place asc, PktT desc, moves_executed"
    return "moves_executed desc, place, PktT"


def _save_partial(args: argparse.Namespace, results: list[dict], *, partial: bool = True) -> None:
    with_moves = [r for r in results if (r.get("moves_executed") or 0) > 0]
    ordered = sorted(results, key=lambda r: _sort_key(r, args.metric))
    best = ordered[0] if ordered else {}
    out: dict = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "games_per_pair": args.games,
        "bots": list(SCREEN_BOTS),
        "metric": _metric_label(args.metric),
        "configs_with_moves": len(with_moves),
        "best": {k: best[k] for k in best if k != "ranking"} if best else {},
        "results": ordered,
    }
    if partial:
        out["partial"] = True
        out["completed"] = len(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_completed_names(out_path: Path) -> set[str]:
    if not out_path.is_file():
        return set()
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    return {r["name"] for r in data.get("results", []) if "name" in r}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8, help="Mecze/parę (parzyste)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "tune_hybrid_sweep_8g.json",
    )
    p.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Podzbiór nazw wariantów (domyślnie wszystkie)",
    )
    p.add_argument(
        "--metric",
        choices=("moves", "pkt"),
        default="moves",
        help="Sortowanie wyników: moves (#56) lub pkt (#58 RR)",
    )
    args = p.parse_args()
    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    variants = SWEEP_VARIANTS
    if args.variants:
        names = args.variants
        by_name = {v["name"]: v for v in SWEEP_VARIANTS}
        variants = [by_name[n] for n in names if n in by_name]
        missing = [n for n in names if n not in by_name]
        if missing:
            log(f"Brak wariantów dla: {missing}")
        if not variants:
            log(f"Brak wariantów dla: {args.variants}")
            return 1

    completed = _load_completed_names(args.out)
    if completed:
        log(f"Wznowienie: pomijam {len(completed)} ukończonych wariantów")
        variants = [v for v in variants if v["name"] not in completed]

    register_all()
    results: list[dict] = []
    if completed and args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        results = list(prev.get("results", []))

    try:
        log(
            f"Hybrid sweep v2: {len(variants)} cfg × RR {args.games}g | "
            f"bots={', '.join(SCREEN_BOTS)}"
        )

        for i, cfg in enumerate(variants, 1):
            name = cfg["name"]
            log(f"=== [{i}/{len(variants)}] {name} ===")
            _apply_cfg(cfg)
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
                **cfg,
                "place": place,
                "hybrid_points": hybrid["points"] if hybrid else None,
                "hybrid_tds_for": hybrid["tds_for"] if hybrid else None,
                "hybrid_td_diff": hybrid["td_diff"] if hybrid else None,
                "hybrid_wdl": (
                    [hybrid["wins"], hybrid["draws"], hybrid["losses"]] if hybrid else None
                ),
                "moves_executed": diag.get("moves_executed", 0),
                "gate_skips": diag.get("gate_skips", 0),
                "exec_fails": diag.get("exec_fails", 0),
                "picks": diag.get("picks", 0),
                "gate_skip_rate": diag.get("gate_skip_rate", 0.0),
                "exec_fail_rate": diag.get("exec_fail_rate", 0.0),
                "pct_template": diag.get("pct_template", 0.0),
                "pct_generated": diag.get("pct_generated", 0.0),
                "diagnostics": diag,
                "ranking": ranking,
            }
            results.append(row)
            log(
                f"  -> place={place} PktT={row['hybrid_points']} "
                f"moves={row['moves_executed']} gate_skip={row['gate_skip_rate']}% "
                f"exec_fail={row['exec_fails']}"
            )
            _save_partial(args, results)

        results.sort(key=lambda r: _sort_key(r, args.metric))
        best = results[0]
        with_moves = [r for r in results if (r.get("moves_executed") or 0) > 0]

        _save_partial(args, results, partial=False)

        log(
            f"BEST {best['name']}: place={best['place']} PktT={best['hybrid_points']} "
            f"moves={best['moves_executed']} "
            f"({len(with_moves)}/{len(results)} cfg z moves>0)"
        )
        log(f"Zapisano -> {args.out}")
        return 0
    finally:
        if pin_backup is not None and not args.out.is_file():
            PIN_PATH.write_text(pin_backup, encoding="utf-8")
        elif pin_backup is not None and results:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
