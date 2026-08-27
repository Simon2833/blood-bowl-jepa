"""Hyperoptymalizacja parametrów agenta formation-jepa (bez retreningu JEPA).

Szeroki grid trybów tie_break / blend / jepa_max + ruchy formacji.
Wyniki: runs/eval/hyperopt_jepa_agent.json + analiza marginesowa parametrów.

Przykład:
  python scripts/hyperopt_jepa_agent.py --phase all --games 8
  python scripts/hyperopt_jepa_agent.py --phase 1 --games 12
  python scripts/hyperopt_jepa_agent.py --resume --confirm-top 15
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache  # noqa: E402
from mag_bb.bots.loaders import load_scripted  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402

DEFAULT_CKPT = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"
OUT_DEFAULT = ROOT / "runs" / "eval" / "hyperopt_jepa_agent.json"
LOCK = ROOT / "runs" / "eval" / ".hyperopt_jepa_agent.lock"

# --- siatki faz ---

PHASE1_TIE_BREAK = {
    "pick_mode": ["tie_break"],
    "delta_override": [0.008, 0.010, 0.012, 0.015, 0.018, 0.020, 0.025, 0.030],
    "proxy_steps": [2, 3, 4, 5],
    "top_k": [2, 3, 4, 6],
    "max_formation_moves": [1],
    "min_path_prob": [0.33],
    "blend_weight": [0.75],
}

PHASE2_TIE_MOVES = {
    "pick_mode": ["tie_break"],
    "delta_override": [0.010, 0.012, 0.015, 0.018, 0.020, 0.025],
    "proxy_steps": [2, 3, 4, 5],
    "top_k": [3],
    "max_formation_moves": [1, 2, 3, 4],
    "min_path_prob": [0.18, 0.25, 0.33, 0.40],
    "blend_weight": [0.75],
}

PHASE3_BLEND = {
    "pick_mode": ["blend"],
    "delta_override": [0.020],
    "blend_weight": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
    "top_k": [3, 6],
    "proxy_steps": [3, 5],
    "max_formation_moves": [1, 2, 3, 4],
    "min_path_prob": [0.15, 0.22, 0.30],
}

PHASE4_JEPA_MAX = {
    "pick_mode": ["jepa_max"],
    "delta_override": [0.001, 0.002, 0.003, 0.005, 0.008, 0.010, 0.015, 0.020],
    "top_k": [3, 4, 6, 8],
    "proxy_steps": [2, 3, 4, 5],
    "max_formation_moves": [1, 2, 3, 4],
    "min_path_prob": [0.25],
    "blend_weight": [0.75],
}

PHASES = {
    "1": ("tie_break_core", PHASE1_TIE_BREAK),
    "2": ("tie_break_moves", PHASE2_TIE_MOVES),
    "3": ("blend", PHASE3_BLEND),
    "4": ("jepa_max", PHASE4_JEPA_MAX),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--phase",
        default="all",
        help="1|2|3|4|all|1,2,3 (fazy siatki)",
    )
    p.add_argument("--games", type=int, default=8, help="Mecze vs scripted na konfigurację")
    p.add_argument("--confirm-top", type=int, default=12, help="Ile top cfg potwierdzić na --confirm-games")
    p.add_argument("--confirm-games", type=int, default=20)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--resume", action="store_true", help="Pomiń już zmierzone config_id")
    p.add_argument("--skip-confirm", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def _config_id(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _expand_grid(grid: dict) -> list[dict]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    out = []
    for combo in product(*vals):
        cfg = dict(zip(keys, combo))
        cfg.setdefault("blend_weight", 0.75)
        out.append(cfg)
    return out


def _register(cfg: dict, ckpt: Path) -> None:
    clear_jepa_scorer_cache()
    FormationJepaBot.register_bot(
        ckpt,
        top_k=int(cfg["top_k"]),
        delta_override=float(cfg["delta_override"]),
        pick_mode=str(cfg["pick_mode"]),
        blend_weight=float(cfg.get("blend_weight", 0.75)),
        max_formation_moves=int(cfg["max_formation_moves"]),
        min_path_prob=float(cfg["min_path_prob"]),
        proxy_steps=int(cfg["proxy_steps"]),
    )


def _eval_cfg(cfg: dict, ckpt: Path, games: int, *, quiet: bool) -> dict:
    load_scripted()
    _register(cfg, ckpt)
    jepa = FormationJepaBot()
    scripted = make_bot("scripted")
    t0 = time.monotonic()
    s = run_matchup(jepa, scripted, games=games, quiet=quiet)
    elapsed = time.monotonic() - t0
    pts = s.home_wins * 3 + s.draws
    opp = s.away_wins * 3 + s.draws
    return {
        "config_id": _config_id(cfg),
        "config": cfg,
        "games": games,
        "wins": s.home_wins,
        "draws": s.draws,
        "losses": s.away_wins,
        "points": pts,
        "opp_points": opp,
        "td_diff": round(s.home_tds - s.away_tds, 3),
        "win_rate": round(s.home_wins / max(games, 1), 4),
        "elapsed_sec": round(elapsed, 1),
    }


def _marginal_analysis(results: list[dict]) -> dict:
    """Średnie pkt vs scripted per wartość każdego parametru (quick insight)."""
    by_param: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r.get("phase") == "confirm":
            continue
        for k, v in r["config"].items():
            by_param[k][str(v)].append(r["points"])
    summary = {}
    for param, buckets in sorted(by_param.items()):
        ranked = sorted(
            ((val, mean(pts), len(pts)) for val, pts in buckets.items()),
            key=lambda x: (-x[1], -x[2]),
        )
        summary[param] = [
            {"value": v, "mean_points": round(m, 2), "n": n} for v, m, n in ranked
        ]
    return summary


def _top_configs(results: list[dict], n: int) -> list[dict]:
    pool = [r for r in results if r.get("phase") != "confirm"]
    seen: set[str] = set()
    unique = []
    for r in sorted(pool, key=lambda x: (-x["points"], -x["td_diff"], -x["win_rate"])):
        cid = r["config_id"]
        if cid in seen:
            continue
        seen.add(cid)
        unique.append(r)
        if len(unique) >= n:
            break
    return unique


def _acquire_lock() -> bool:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            os.kill(int(LOCK.read_text().strip()), 0)
            print(f"Hyperopt juz dziala - {LOCK}")
            return False
        except (OSError, ValueError):
            LOCK.unlink(missing_ok=True)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    return True


def _release_lock() -> None:
    LOCK.unlink(missing_ok=True)


def _load_out(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"results": [], "meta": {}}


def _parse_phases(raw: str) -> list[str]:
    if raw == "all":
        return ["1", "2", "3", "4"]
    return [p.strip() for p in raw.split(",") if p.strip()]


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0 or args.confirm_games % 2 != 0:
        print("--games i --confirm-games muszą być parzyste")
        return 1
    ckpt = args.checkpoint
    if not ckpt.is_file():
        print(f"Brak checkpointu: {ckpt}")
        return 1
    if not _acquire_lock():
        return 1

    phases = _parse_phases(args.phase)
    data = _load_out(args.out) if args.resume else {"results": [], "meta": {}}
    done_ids = {r["config_id"] for r in data.get("results", [])}

    all_cfgs: list[tuple[str, dict]] = []
    for ph in phases:
        if ph not in PHASES:
            print(f"Nieznana faza: {ph}")
            _release_lock()
            return 1
        name, grid = PHASES[ph]
        for cfg in _expand_grid(grid):
            all_cfgs.append((name, cfg))

    total = len(all_cfgs)
    todo = [(ph, cfg) for ph, cfg in all_cfgs if _config_id(cfg) not in done_ids]
    print(
        f"Hyperopt agent JEPA | ckpt={ckpt.parent.name} | "
        f"fazy={phases} | configs={total} (do zrobienia: {len(todo)}) | "
        f"{args.games}g/config vs scripted\n"
    )

    try:
        for i, (phase_name, cfg) in enumerate(todo, 1):
            row = _eval_cfg(cfg, ckpt, args.games, quiet=args.quiet)
            row["phase"] = phase_name
            row["checkpoint"] = str(ckpt).replace("\\", "/")
            row["measured_at"] = datetime.now().isoformat(timespec="seconds")
            data.setdefault("results", []).append(row)
            print(
                f"[{i}/{len(todo)}] {phase_name}  "
                f"pkt={row['points']}:{row['opp_points']}  "
                f"delta={cfg.get('delta_override')} mode={cfg['pick_mode']} "
                f"proxy={cfg['proxy_steps']} top_k={cfg['top_k']} "
                f"moves={cfg['max_formation_moves']} path={cfg['min_path_prob']}"
                + (
                    f" blend={cfg.get('blend_weight')}"
                    if cfg["pick_mode"] == "blend"
                    else ""
                )
            )
            if i % 10 == 0:
                data["marginal"] = _marginal_analysis(data["results"])
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
                )

        data["marginal"] = _marginal_analysis(data["results"])
        top = _top_configs(data["results"], args.confirm_top)
        data["top_by_points"] = [
            {"rank": i + 1, **{k: r[k] for k in ("config_id", "config", "points", "opp_points", "td_diff", "phase", "games")}}
            for i, r in enumerate(top)
        ]

        if not args.skip_confirm and top:
            print(f"\n--- Potwierdzenie top {len(top)} na {args.confirm_games} meczach ---")
            for rank, base in enumerate(top, 1):
                cid = base["config_id"]
                if any(
                    r.get("phase") == "confirm" and r["config_id"] == cid
                    for r in data["results"]
                ):
                    continue
                row = _eval_cfg(base["config"], ckpt, args.confirm_games, quiet=args.quiet)
                row["phase"] = "confirm"
                row["rank_from_sweep"] = rank
                row["sweep_games"] = base["games"]
                row["sweep_points"] = base["points"]
                row["checkpoint"] = str(ckpt).replace("\\", "/")
                row["measured_at"] = datetime.now().isoformat(timespec="seconds")
                data["results"].append(row)
                print(
                    f"  #{rank} confirm {args.confirm_games}g: "
                    f"{row['points']}:{row['opp_points']} (sweep {base['points']} pkt)"
                )

            confirmed = [
                r for r in data["results"]
                if r.get("phase") == "confirm"
            ]
            if confirmed:
                best_c = max(confirmed, key=lambda r: (r["points"], r["td_diff"]))
                data["best_confirmed"] = {
                    k: best_c[k]
                    for k in ("config_id", "config", "points", "opp_points", "td_diff", "games")
                }

        data["meta"] = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": str(ckpt).replace("\\", "/"),
            "phases": phases,
            "games_per_config": args.games,
            "confirm_games": args.confirm_games,
            "total_configs": total,
            "measured": len([r for r in data["results"] if r.get("phase") != "confirm"]),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nZapisano -> {args.out}")
        if data.get("top_by_points"):
            b = data["top_by_points"][0]
            print(
                f"Top sweep: {b['points']} pkt ({b['games']}g) "
                f"mode={b['config']['pick_mode']} id={b['config_id']}"
            )
        if data.get("best_confirmed"):
            bc = data["best_confirmed"]
            print(
                f"Top confirm: {bc['points']} pkt ({bc['games']}g) id={bc['config_id']}"
            )
        print("\nMarginesy (srednie pkt) - top wartosc per parametr:")
        for param, rows in (data.get("marginal") or {}).items():
            if rows:
                print(f"  {param}: {rows[0]['value']} (mean={rows[0]['mean_points']}, n={rows[0]['n']})")
        return 0
    finally:
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
