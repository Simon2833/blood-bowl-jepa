"""Potwierdzenie H2H hybrid vs przeciwnik — wielokrotne runy, mediana, opcjonalna kontrola."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot  # noqa: E402
from mag_bb.bots.registry import make_bot, register_all  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402
from tune_hybrid_sweep import PIN_PATH, apply_variant  # noqa: E402

HYBRID = "formation-hybrid-jepa"
DREF = "drefsante"
TOUR = "formation-jepa-tour"
DEFAULT_CFGS = ("exec_split_pick_jepa_max", "exec_split_33")


def _h2h(home_id: str, away_id: str, games: int, quiet: bool) -> dict:
    home = make_bot(home_id)
    away = make_bot(away_id)
    s = run_matchup(home, away, games=games, quiet=quiet)
    pts_home = 3 * s.home_wins + s.draws
    pts_away = 3 * s.away_wins + s.draws
    return {
        "home": home_id,
        "away": away_id,
        "games": games,
        "home_wdl": [s.home_wins, s.draws, s.away_wins],
        "away_wdl": [s.away_wins, s.draws, s.home_wins],
        "home_points": pts_home,
        "away_points": pts_away,
        "fixed_pkt_home": pts_home,
        "fixed_pkt_away": pts_away,
        "home_tds": s.home_tds,
        "away_tds": s.away_tds,
        "td_avg_home_from_score": s.home_tds,
        "td_avg_away_from_score": s.away_tds,
        "home_cas": s.home_cas_inflicted,
        "away_cas": s.away_cas_inflicted,
    }


def _pairwise_both(bot_a: str, bot_b: str, games: int, quiet: bool) -> dict:
    a = _h2h(bot_a, bot_b, games, quiet)
    b = _h2h(bot_b, bot_a, games, quiet)
    a_pts = a["home_points"] + b["away_points"]
    b_pts = a["away_points"] + b["home_points"]
    return {
        "bot_a": bot_a,
        "bot_b": bot_b,
        "games_per_orientation": games,
        "total_games": 2 * games,
        "bot_a_points": a_pts,
        "bot_b_points": b_pts,
        "a_as_home": a,
        "a_as_away": b,
    }


def _verdict(a_pts: float, b_pts: float) -> str:
    diff = a_pts - b_pts
    if diff > 15:
        return "clear_win_a"
    if diff > 5:
        return "win_a"
    if diff >= -5:
        return "draw"
    if diff >= -15:
        return "win_b"
    return "clear_win_b"


def _save_partial(out_path: Path, payload: dict, *, partial: bool = True) -> None:
    data = dict(payload)
    if partial:
        data["partial"] = True
        data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_resume(out_path: Path) -> dict | None:
    if not out_path.is_file():
        return None
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not data.get("partial"):
        return None
    return data


def _summarize_runs(runs: list[dict], *, a_key: str, b_key: str) -> dict:
    a_pts = [r[a_key] for r in runs]
    b_pts = [r[b_key] for r in runs]
    med_a = statistics.median(a_pts)
    med_b = statistics.median(b_pts)
    return {
        "repeats": len(runs),
        "a_points_median": med_a,
        "b_points_median": med_b,
        "a_points_min": min(a_pts),
        "a_points_max": max(a_pts),
        "b_points_min": min(b_pts),
        "b_points_max": max(b_pts),
        "median_diff_a_minus_b": med_a - med_b,
        "verdict": _verdict(med_a, med_b),
        "runs": runs,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cfg",
        nargs="*",
        default=list(DEFAULT_CFGS),
        help="Warianty hybrid z tune_hybrid_sweep",
    )
    p.add_argument("--repeats", type=int, default=3, help="Powtórzenia H2H na cfg")
    p.add_argument("--h2h-games", type=int, default=100, help="Mecze na orientację (×2)")
    p.add_argument(
        "--opponent",
        default=DREF,
        help="Przeciwnik hybrid (domyślnie drefsante)",
    )
    p.add_argument("--control-tour", action="store_true", default=True)
    p.add_argument("--no-control-tour", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs/eval/hybrid_vs_drefsante_confirm.json",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Wznów z partial JSON (pomiń ukończone runy)",
    )
    args = p.parse_args()
    if args.h2h_games % 2:
        log("Błąd: --h2h-games musi być parzyste")
        return 1

    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    opponent = args.opponent
    opp_short = opponent.replace("formation-", "").replace("-jepa", "")

    resumed = _load_resume(args.out) if args.resume else None
    payload: dict = resumed or {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "hybrid_h2h_confirm_v1",
        "opponent": opponent,
        "h2h_games_per_orientation": args.h2h_games,
        "repeats_per_cfg": args.repeats,
        "hybrid_cfgs": {},
    }
    if resumed:
        log(f"Wznowienie z {args.out} (partial)")

    try:
        register_all()

        if args.control_tour and not args.no_control_tour and opponent == DREF:
            ctrl = payload.get("control_tour_vs_drefsante") or {}
            control_runs: list[dict] = list(ctrl.get("runs", []))
            done = len(control_runs)
            if done >= args.repeats and ctrl.get("verdict"):
                log(f"=== KONTROLA: pomijam ({done} runów gotowych) ===")
            else:
                log(f"=== KONTROLA: tour vs drefsante ({args.repeats}× {args.h2h_games}g×2) ===")
                for i in range(done + 1, args.repeats + 1):
                    log(f"  kontrola run {i}/{args.repeats}")
                    pw = _pairwise_both(TOUR, DREF, args.h2h_games, args.quiet)
                    control_runs.append(pw)
                    log(
                        f"    tour Pkt={pw['bot_a_points']} dref Pkt={pw['bot_b_points']} "
                        f"({pw['total_games']} meczy)"
                    )
                    payload["control_tour_vs_drefsante"] = _summarize_runs(
                        control_runs, a_key="bot_a_points", b_key="bot_b_points",
                    )
                    _save_partial(args.out, payload)

        for cfg_name in args.cfg:
            existing = payload.setdefault("hybrid_cfgs", {}).get(cfg_name, {})
            cfg_runs: list[dict] = list((existing.get("summary") or {}).get("runs", []))
            done = len(cfg_runs)
            if done >= args.repeats and (existing.get("summary") or {}).get("verdict"):
                log(f"=== HYBRID cfg={cfg_name}: pomijam ({done} runów gotowych) ===")
                continue

            log(
                f"=== HYBRID cfg={cfg_name} vs {opponent} "
                f"({args.repeats}× {args.h2h_games}g×2) ==="
            )
            cfg = apply_variant(cfg_name)
            for i in range(done + 1, args.repeats + 1):
                FormationHybridJepaBot.reset_source_stats()
                log(f"  run {i}/{args.repeats}")
                pw = _pairwise_both(HYBRID, opponent, args.h2h_games, args.quiet)
                diag = FormationHybridJepaBot.get_source_stats()
                row = {**pw, "diagnostics": diag, "run_index": i}
                cfg_runs.append(row)
                log(
                    f"    hybrid Pkt={pw['bot_a_points']} {opp_short} Pkt={pw['bot_b_points']} "
                    f"moves={diag.get('moves_executed', 0)} pct_gen={diag.get('pct_generated', 0)}%"
                )
                summary = _summarize_runs(cfg_runs, a_key="bot_a_points", b_key="bot_b_points")
                payload["hybrid_cfgs"][cfg_name] = {
                    "hybrid_cfg": cfg,
                    "summary": summary,
                }
                _save_partial(args.out, payload)

            summary = payload["hybrid_cfgs"][cfg_name]["summary"]
            med_h = summary["a_points_median"]
            med_d = summary["b_points_median"]
            log(
                f"  MEDIAN cfg={cfg_name}: hybrid Pkt={med_h} vs {opp_short} Pkt={med_d} "
                f"({summary['verdict']})"
            )

        payload.pop("partial", None)
        payload["completed_at"] = datetime.now().isoformat(timespec="seconds")
        _save_partial(args.out, payload, partial=False)
        log(f"Zapisano -> {args.out}")
        return 0
    finally:
        if pin_backup is not None:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
