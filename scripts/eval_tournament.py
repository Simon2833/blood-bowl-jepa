"""Kanon turnieju RR — główna metryka projektu (najlepszy vs wszystkich, nie vs jeden bot)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import (  # noqa: E402
    EvalReport,
    build_ranking,
    print_ranking,
    run_round_robin_eval,
)
from mag_bb.eval.bots import ALL_BOTS, TOURNAMENT_BOTS  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

# Protokół zamrożony: nie zmieniać bez nowego wpisu w KRONIKA
PROTOCOL = {
    "name": "tournament_v1",
    "games_per_pair_default": 8,
    "bots": list(TOURNAMENT_BOTS),
    "primary_metric": "ranking_points_3_1_0",
    "secondary_metric": "sum_tds_for",
    "tie_break": "PktT then SumTD then td_diff",
    "note": (
        "Cel: wygrać turniej RR (PktT), przy remisie pkt wyżej kto zdobył więcej TD (SumTD). "
        "Pairwise vs scripted (31:22) to wynik pomocniczy."
    ),
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--games",
        type=int,
        default=PROTOCOL["games_per_pair_default"],
        help="Mecze na parę (parzyste; kanon=8)",
    )
    p.add_argument(
        "--bots",
        nargs="*",
        default=None,
        choices=ALL_BOTS,
        help=f"Domyślnie protokół: {', '.join(TOURNAMENT_BOTS)}",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON (domyślnie runs/eval/tournament_v1_<stamp>.json)",
    )
    p.add_argument("--quiet", action="store_true", help="Wycisz mecze (zalecane z drefsante)")
    args = p.parse_args()

    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    bots = tuple(dict.fromkeys(args.bots)) if args.bots else TOURNAMENT_BOTS
    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "runs" / "eval" / f"tournament_v1_{stamp}.json"

    log(
        f"Turniej {PROTOCOL['name']}: {', '.join(bots)} | "
        f"{args.games} meczy/para | metryka={PROTOCOL['primary_metric']}"
    )
    register_all()
    stats, pairs = run_round_robin_eval(games=args.games, bots=bots, quiet=args.quiet)
    print_ranking(stats)

    report = EvalReport(
        created_at=datetime.now().isoformat(timespec="seconds"),
        games_per_pair=args.games,
        bots=list(bots),
        pairs=pairs,
        ranking=build_ranking(stats),
    )
    payload = report.to_dict()
    payload["protocol"] = PROTOCOL
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Zapisano -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
