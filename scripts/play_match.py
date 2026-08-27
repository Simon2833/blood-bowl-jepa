"""Mecz bot vs bot (Bot Bowl V config)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import bot_status, make_bot  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mecz dwóch botów (competition / bot-bowl.json).")
    p.add_argument("home", help="Bot A (domyślnie home w meczu 1)")
    p.add_argument("away", help="Bot B")
    p.add_argument("--games", type=int, default=2, help="Parzysta liczba meczów (alternacja stron)")
    p.add_argument("--record", action="store_true", help="Zapis replay (botbowl)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        home = make_bot(args.home)
        away = make_bot(args.away)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"Blad: {e}")
        return 1

    print(f"Mecz: {home.name} vs {away.name}  (games={args.games}, competition)")
    summary = run_matchup(home, away, games=args.games, record=args.record)
    print(
        f"\nPodsumowanie ({args.home} jako bot A): "
        f"W/D/L={summary.home_wins}/{summary.draws}/{summary.away_wins} "
        f"td={summary.home_tds:.1f}:{summary.away_tds:.1f} "
        f"win_rate={summary.home_win_rate:.0%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
