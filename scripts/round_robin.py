"""Round-robin wszystkich botow + ranking (Bot Bowl V)."""
from __future__ import annotations

import argparse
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
    save_report,
)
from mag_bb.eval.bots import ALL_BOTS, EVAL_BOTS  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=2, help="Mecze na parę (parzyste)")
    p.add_argument(
        "--bots",
        nargs="*",
        default=list(EVAL_BOTS),
        choices=ALL_BOTS,
        help="Lista botow (domyslnie ewaluacja bez random)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Zapisz wyniki do JSON (runs/eval/...)",
    )
    args = p.parse_args()
    if args.games % 2 != 0:
        print("Blad: --games musi byc parzyste")
        return 1

    bots = tuple(dict.fromkeys(args.bots))
    print(f"Round-robin: {', '.join(bots)}  |  {args.games} meczy / para")

    register_all()

    stats, pairs = run_round_robin_eval(games=args.games, bots=bots)
    print_ranking(stats)

    if args.out is not None:
        report = EvalReport(
            created_at=datetime.now().isoformat(timespec="seconds"),
            games_per_pair=args.games,
            bots=list(bots),
            pairs=pairs,
            ranking=build_ranking(stats),
        )
        save_report(report, args.out)
        print(f"\nZapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
