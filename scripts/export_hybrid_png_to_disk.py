"""Eksport PNG formacji hybrid vs drefsante → pliki w export/ (+ opcjonalnie .zip).

Bez serwera WWW. Otwórz folder w Explorerze po zakończeniu.

  .venv\\Scripts\\python.exe scripts/export_hybrid_png_to_disk.py
  .venv\\Scripts\\python.exe scripts/export_hybrid_png_to_disk.py --count 24 --zip
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
EXPORT = ROOT / "scripts" / "export_hybrid_formation_examples.py"
DEFAULT_OUT = ROOT / "export" / "hybrid_vs_drefsante"


def _zip_dir(folder: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(folder.parent).as_posix())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default="jepa_max_tplquota2_guard")
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--zip", action="store_true", help="Po eksporcie: export/hybrid_vs_drefsante.zip")
    args = p.parse_args()

    if not PY.is_file():
        print("Brak .venv", file=sys.stderr)
        return 1

    out = args.out.resolve()
    if out.exists():
        for child in out.iterdir():
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
    out.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(PY),
        str(EXPORT),
        "--cfg",
        args.cfg,
        "--away",
        "drefsante",
        "--select",
        "any",
        "--count",
        str(args.count),
        "--games",
        str(args.games),
        "--seed",
        str(args.seed),
        "--out",
        str(out),
    ]
    print("Eksport PNG →", out)
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        return rc

    readme = out / "README.txt"
    readme.write_text(
        "PNG: hybrid vs drefsante (mecz). Niebieski=hybrid, szary=drefsante.\n"
        f"Konfiguracja: {args.cfg}. Pliki example_XX.png + index.json.\n",
        encoding="utf-8",
    )

    if args.zip:
        zpath = out.parent / f"{out.name}.zip"
        _zip_dir(out, zpath)
        print("ZIP →", zpath)

    n = len(list(out.glob("example_*.png")))
    print(f"Gotowe: {n} PNG w {out}")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
