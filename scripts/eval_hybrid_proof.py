"""Dowód siły hybrid exec_split_33: RR confirm + H2H vs tour i drefsante."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot  # noqa: E402
from mag_bb.bots.registry import make_bot, register_all  # noqa: E402
from mag_bb.eval.ablation import build_ranking, print_ranking, run_round_robin_eval  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402
from tune_hybrid_sweep import PIN_PATH, SCREEN_BOTS, apply_variant  # noqa: E402

HYBRID = "formation-hybrid-jepa"
CFG = "exec_split_33"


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
        "home_tds": s.home_tds,
        "away_tds": s.away_tds,
        "home_cas": s.home_cas_inflicted,
        "away_cas": s.away_cas_inflicted,
    }


def _pairwise_both(hybrid_id: str, opp_id: str, games: int, quiet: bool) -> dict:
    a = _h2h(hybrid_id, opp_id, games, quiet)
    b = _h2h(opp_id, hybrid_id, games, quiet)
    # Suma punktów hybrid jako home + hybrid jako away (alternacja stron)
    hybrid_pts = a["home_points"] + b["away_points"]
    opp_pts = a["away_points"] + b["home_points"]
    return {
        "opponent": opp_id,
        "games_per_orientation": games,
        "total_games": 2 * games,
        "hybrid_points": hybrid_pts,
        "opponent_points": opp_pts,
        "hybrid_as_home": a,
        "hybrid_as_away": b,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default=CFG)
    p.add_argument("--rr-games", type=int, default=50, help="Mecze/parę w turnieju RR")
    p.add_argument("--h2h-games", type=int, default=50, help="Mecze na orientację w H2H")
    p.add_argument("--skip-rr", action="store_true")
    p.add_argument("--skip-h2h", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "hybrid_proof_exec_split_33.json",
    )
    args = p.parse_args()
    if args.rr_games % 2 or args.h2h_games % 2:
        log("Błąd: --rr-games i --h2h-games muszą być parzyste")
        return 1

    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    out: dict = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "hybrid_proof_v1",
        "cfg": args.cfg,
    }

    try:
        cfg = apply_variant(args.cfg)
        out["hybrid_cfg"] = cfg
        register_all()
        FormationHybridJepaBot.reset_source_stats()

        if not args.skip_rr:
            log(f"=== RR {args.rr_games}g | {', '.join(SCREEN_BOTS)} ===")
            stats, pairs = run_round_robin_eval(
                games=args.rr_games, bots=SCREEN_BOTS, quiet=args.quiet
            )
            print_ranking(stats)
            ranking = build_ranking(stats)
            diag = FormationHybridJepaBot.get_source_stats()
            hybrid = next(r for r in ranking if r["bot_id"] == HYBRID)
            place = next(i for i, r in enumerate(ranking, 1) if r["bot_id"] == HYBRID)
            out["round_robin"] = {
                "games_per_pair": args.rr_games,
                "ranking": ranking,
                "pairs": [pr.to_dict() for pr in pairs],
                "hybrid_place": place,
                "hybrid_points": hybrid["points"],
                "hybrid_sum_tds": hybrid["tds_for"],
                "diagnostics": diag,
            }
            log(
                f"RR: hybrid place={place} PktT={hybrid['points']} "
                f"moves={diag.get('moves_executed', 0)}"
            )

        if not args.skip_h2h:
            for opp in ("formation-jepa-tour", "drefsante"):
                log(f"=== H2H hybrid vs {opp} ({args.h2h_games}g × 2 orientacje) ===")
                pw = _pairwise_both(HYBRID, opp, args.h2h_games, args.quiet)
                log(
                    f"  hybrid Pkt={pw['hybrid_points']} vs {opp} Pkt={pw['opponent_points']} "
                    f"({pw['total_games']} meczy)"
                )
                out.setdefault("h2h", {})[opp] = pw

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"Zapisano -> {args.out}")
        return 0
    finally:
        if pin_backup is not None:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
