"""Przywróć PNG z export/_zip_restore (jak example_02) — bez repaint/fix nagłówka."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_DIR = ROOT / "export" / "_zip_restore"
DEST = ROOT / "export" / "hybrid_vs_drefsante"
TOP5 = ROOT / "export" / "hybrid_top5_jepa"
TOP5_NAMES = (
    "example_01.png",
    "example_03.png",
    "example_08.png",
    "example_18.png",
    "example_21.png",
)


def main() -> int:
    if not ZIP_DIR.is_dir():
        print("Brak export/_zip_restore (rozpakuj hybrid_vs_drefsante.zip)", file=sys.stderr)
        return 1
    pngs = sorted(ZIP_DIR.glob("example_*.png"))
    if not pngs:
        print("Brak PNG w zip restore", file=sys.stderr)
        return 1
    DEST.mkdir(parents=True, exist_ok=True)
    TOP5.mkdir(parents=True, exist_ok=True)
    for src in pngs:
        shutil.copy2(src, DEST / src.name)
    for name in TOP5_NAMES:
        src = ZIP_DIR / name
        if src.is_file():
            shutil.copy2(src, TOP5 / name)
    idx = ZIP_DIR / "index.json"
    if idx.is_file():
        shutil.copy2(idx, DEST / "index.json")
    print(f"Przywrócono {len(pngs)} PNG -> {DEST}")
    print(f"Top5 -> {TOP5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
