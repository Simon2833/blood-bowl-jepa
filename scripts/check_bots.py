"""Sprawdz dostepnosc botow konkursowych."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import bot_status, list_bot_ids, register_all  # noqa: E402

CANDIDATES = (
    "random",
    "scripted",
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-dref",
    "mimicbot",
    "drefsante",
)


def main() -> int:
    register_all()
    registered = list_bot_ids()
    print("Zarejestrowane w botbowl:", ", ".join(registered))
    print()
    for bot_id in CANDIDATES:
        print(f"  {bot_id:12} - {bot_status(bot_id)}")
    print()
    print("Przyklady:")
    print("  python scripts/play_match.py formation-jepa scripted --games 4")
    print("  python scripts/eval_ablation.py --games 4")
    print("  python scripts/play_match.py drefsante scripted --games 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
