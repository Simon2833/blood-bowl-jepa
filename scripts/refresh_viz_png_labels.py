"""Przerysuj PNG z istniejacego index.json (nowe napisy, ten sam snap nieodtwarzalny).

Uzyj export od nowa jesli potrzebujesz swiezych stanow. Ten skrypt tylko gdy
masz juz metadane — wiec na razie: re-export.

Wywoluje export dla folderow dref z tymi samymi parametrami co wczesniej.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
EXPORT = ROOT / "scripts" / "export_hybrid_formation_examples.py"

JOBS = (
    (
        "--cfg jepa_max_tplquota2_guard --away drefsante --select any "
        "--count 24 --games 150 --seed 42 --out runs/viz/hybrid_dref_audit_24b",
    ),
    ("--away drefsante --select good --count 4 --games 150 --seed 43 --out runs/viz/hybrid_dref_good",),
    ("--away drefsante --select bad --count 6 --games 150 --seed 42 --out runs/viz/hybrid_dref_questionable",),
    ("--away drefsante --select bad --count 4 --games 120 --seed 44 --out runs/viz/hybrid_dref_bad_topk",),
)


def main() -> int:
    if not PY.is_file():
        print("Brak .venv", file=sys.stderr)
        return 1
    for (args,) in JOBS:
        cmd = [str(PY), str(EXPORT), *args.split()]
        print(">", " ".join(cmd))
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            return rc
    agg = [str(PY), str(ROOT / "scripts" / "aggregate_viz_indexes.py")]
    return subprocess.call(agg, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
