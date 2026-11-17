"""Nagraj trajektorie JEPA z meczów formation-hybrid-jepa (F6 planu generated vs tpl)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mag_bb.jepa.progress import log  # noqa: E402
from tune_hybrid_sweep import PIN_PATH, apply_variant  # noqa: E402

PY = sys.executable
DEFAULT_CFG = "exec_split_33"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default=DEFAULT_CFG, help="Wariant hybrid (pin przez apply_variant)")
    p.add_argument("--home", default="formation-hybrid-jepa")
    p.add_argument("--away", default="scripted")
    p.add_argument("--games", type=int, default=50)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions_hybrid",
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    try:
        apply_variant(args.cfg)
        log(f"Nagrywanie hybrid trajektorii: cfg={args.cfg} {args.home} vs {args.away}")
        cmd = [
            PY,
            str(ROOT / "scripts" / "record_jepa_data.py"),
            args.home,
            args.away,
            "--games",
            str(args.games),
            "--out",
            str(args.out),
        ]
        if args.verify:
            cmd.append("--verify")
        return subprocess.call(cmd, cwd=ROOT)
    finally:
        if pin_backup is not None:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
