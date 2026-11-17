"""Przerysuj 5 wybranych PNG (nowe napisy) — ten sam seed co audit_24b."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
EXPORT = ROOT / "scripts" / "export_hybrid_formation_examples.py"
TOP5 = ("example_01.png", "example_03.png", "example_08.png", "example_18.png", "example_21.png")
STAGING = ROOT / "runs" / "viz" / "_rerender_top5_staging"
OUT = ROOT / "export" / "hybrid_top5_jepa"


def main() -> int:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True)

    cmd = [
        str(PY),
        str(EXPORT),
        "--cfg",
        "jepa_max_tplquota2_guard",
        "--away",
        "drefsante",
        "--select",
        "any",
        "--count",
        "24",
        "--games",
        "100",
        "--seed",
        "42",
        "--allow-unbalanced-pitch",  # ten sam seed co pierwszy audit_24b
        "--out",
        str(STAGING),
    ]
    print("Eksport (seed 42, staging)...")
    if subprocess.call(cmd, cwd=ROOT) != 0:
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    for name in TOP5:
        src = STAGING / name
        if not src.is_file():
            print(f"Brak {name} w staging — zmieniony seed/run?", file=sys.stderr)
            return 1
        shutil.copy2(src, OUT / name)
        shutil.copy2(src, ROOT / "export" / "hybrid_vs_drefsante" / name)

    idx = json.loads((STAGING / "index.json").read_text(encoding="utf-8"))
    (OUT / "index.json").write_text(
        json.dumps(
            {
                "files": list(TOP5),
                "subset_from": str(STAGING.relative_to(ROOT)).replace("\\", "/"),
                "hybrid_cfg": idx.get("hybrid_cfg"),
                "examples": [e for e in idx["examples"] if e["png"] in TOP5],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Zapisano →", OUT)
    for name in TOP5:
        print(" ", OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
