"""Check self-play champion vs kanon v1; opcjonalnie RR z wariantem tour (selfplay ckpt)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import register_tour_variant  # noqa: E402
from mag_bb.bots.registry import make_bot, register_all  # noqa: E402
from mag_bb.eval.ablation import EvalReport, build_ranking, run_round_robin_eval  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

SELFPLAY_TOUR_ID = "formation-jepa-tour-selfplay"


def _pkt(wins: int, draws: int) -> int:
    return 3 * wins + draws


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Champion ckpt (domyślnie runs/jepa/selfplay/CHAMPION)",
    )
    p.add_argument("--games", type=int, default=100, help="H2H vs v1 (parzyste)")
    p.add_argument(
        "--rr-games",
        type=int,
        default=0,
        help="Jeśli >0 i margin H2H >= --rr-min-margin, RR N gier/parę (6 botów)",
    )
    p.add_argument(
        "--rr-min-margin",
        type=int,
        default=6,
        help="Min. przewaga PktT champion vs v1 w H2H, żeby odpalić RR",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON (domyślnie runs/eval/selfplay_checkpoint_<stamp>.json)",
    )
    p.add_argument("--force-rr", action="store_true", help="RR nawet przy słabym H2H")
    return p.parse_args()


def _h2h_vs_v1(champ_ckpt: Path, games: int) -> dict:
    champ_cls = register_tour_variant(SELFPLAY_TOUR_ID, champ_ckpt)
    champ = champ_cls()
    v1 = make_bot("formation-jepa-tour")
    outcomes = run_games(
        champ,
        v1,
        games=games,
        verbose=False,
        quiet=True,
        progress_prefix="H2H-v1",
    )
    wins = sum(1 for o in outcomes if o.result == "W")
    losses = sum(1 for o in outcomes if o.result == "L")
    draws = sum(1 for o in outcomes if o.result == "D")
    champ_pkt = _pkt(wins, draws)
    v1_pkt = _pkt(losses, draws)
    return {
        "games": games,
        "champ_wdl": [wins, draws, losses],
        "champ_pkt": champ_pkt,
        "v1_pkt": v1_pkt,
        "margin_pkt": champ_pkt - v1_pkt,
        "champ_ckpt": str(champ_ckpt).replace("\\", "/"),
    }


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        log("Błąd: --games parzyste")
        return 1

    pin = ROOT / "runs" / "jepa" / "selfplay" / "CHAMPION"
    ckpt = resolve_jepa_checkpoint(args.ckpt or pin.read_text(encoding="utf-8").strip())
    log(f"Champion ckpt: {ckpt}")

    register_all()
    h2h = _h2h_vs_v1(ckpt, args.games)
    log(
        f"H2H vs v1: champ {h2h['champ_pkt']} — v1 {h2h['v1_pkt']} "
        f"(margin {h2h['margin_pkt']}) WDL={h2h['champ_wdl']}"
    )

    payload: dict = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "h2h_vs_v1": h2h,
        "rr": None,
        "checkpoint_scripted_untouched": True,
    }

    do_rr = args.rr_games > 0 and (
        args.force_rr or h2h["margin_pkt"] >= args.rr_min_margin
    )
    if args.rr_games > 0 and not do_rr:
        log(
            f"Pominięto RR: margin {h2h['margin_pkt']} < {args.rr_min_margin} "
            f"(użyj --force-rr)"
        )

    if do_rr:
        if args.rr_games % 2 != 0:
            log("Błąd: --rr-games parzyste")
            return 1
        register_tour_variant(SELFPLAY_TOUR_ID, ckpt)
        bots = (
            "scripted",
            "drefsante",
            "formation-baseline",
            "formation-jepa",
            "formation-jepa-tour",
            SELFPLAY_TOUR_ID,
        )
        log(f"RR {args.rr_games}g/parę: {', '.join(bots)}")
        stats, pairs = run_round_robin_eval(
            games=args.rr_games, bots=bots, quiet=True
        )
        ranking = build_ranking(stats)
        payload["rr"] = {
            "games_per_pair": args.rr_games,
            "bots": list(bots),
            "ranking": ranking,
            "pairs": [p.to_dict() for p in pairs],
        }
        for i, s in enumerate(ranking, 1):
            log(
                f"  #{i} {s['bot_id']} PktT={s['points']} "
                f"SumTD={s['tds_for']:.1f} WDL={s['wins']}-{s['draws']}-{s['losses']}"
            )

    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "runs" / "eval" / f"selfplay_checkpoint_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Zapisano {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
