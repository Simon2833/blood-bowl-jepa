"""Ablation: formation-baseline vs formation-jepa vs boty referencyjne."""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import run_ablation  # noqa: E402
from mag_bb.eval.bots import ALL_BOTS, EVAL_BOTS, EVAL_BOTS_QUICK  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=4, help="Mecze na parę (parzyste)")
    p.add_argument(
        "--bots",
        nargs="*",
        default=None,
        choices=ALL_BOTS,
        help="Lista botów (domyślnie pełna ewaluacja bez random)",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Alias — ten sam zestaw co domyślny (baseline, jepa, scripted, drefsante)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Ścieżka JSON (domyślnie runs/eval/<timestamp>.json)",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Wycisz logi meczów (zalecane przy drefsante)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    if args.bots:
        bots = tuple(dict.fromkeys(args.bots))
    elif args.quick:
        bots = EVAL_BOTS_QUICK
    else:
        bots = EVAL_BOTS

    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "runs" / "eval" / f"ablation_{stamp}.json"

    log(f"Ablation: {', '.join(bots)} | {args.games} meczy/para | out={out}")
    register_all()
    run_ablation(games=args.games, bots=bots, out=out, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
