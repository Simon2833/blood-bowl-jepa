"""Zamroź checkpointy v1: baseline formation-jepa + eksperyment formation-jepa-dref."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.jepa.versions import V1_MANIFEST, freeze_v1  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="Nadpisz istniejący v1")
    p.add_argument("--baseline", type=Path, default=None, help="Źródło baseline best.pt")
    p.add_argument("--dref", type=Path, default=None, help="Źródło dref best.pt")
    args = p.parse_args()

    manifest = freeze_v1(
        baseline_src=args.baseline,
        dref_src=args.dref,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nZamrożono v1 -> {V1_MANIFEST.parent}")
    print("  formation-jepa     -> runs/jepa/v1/baseline_jepa/best.pt")
    print("  formation-jepa-dref -> runs/jepa/v1/dref_jepa/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
