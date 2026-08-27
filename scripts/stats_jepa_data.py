"""Statystyki shardów JEPA w data/jepa/transitions."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _kind(name: str) -> str:
    if "random" in name:
        return "random"
    if "drefsante" in name:
        return "drefsante"
    if "scripted" in name:
        return "scripted"
    return "other"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions",
    )
    p.add_argument(
        "--count-pairs",
        action="store_true",
        help="Policz pary (wolne — ładuje każdy shard)",
    )
    args = p.parse_args()
    shards = sorted(args.data.glob("*.pt"))
    if not shards:
        print(f"Brak shardów w {args.data}")
        return 1

    kinds = Counter(_kind(p.name) for p in shards)
    print(f"Shardy: {len(shards)}")
    for key in ("scripted", "drefsante", "random", "other"):
        if kinds[key]:
            print(f"  {key}: {kinds[key]}")

    if args.count_pairs:
        import torch

        total_pairs = 0
        for path in shards:
            meta = torch.load(path, weights_only=False)
            total_pairs += len(meta["k"])
        print(f"  ~{total_pairs:,} par (kroki × horyzonty)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
