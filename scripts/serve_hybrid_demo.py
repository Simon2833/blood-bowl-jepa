"""Web Bot Bowl: demo formation-hybrid-jepa (jepa_max) w przeglądarce.

Uruchom (wymaga venv projektu):
  .venv\\Scripts\\python.exe scripts/serve_hybrid_demo.py

Potem http://127.0.0.1:5000 — mecz formation-hybrid-jepa vs scripted (lub human).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _reexec_in_venv() -> None:
    if os.environ.get("MAG_BB_VENV_REEXEC") == "1":
        return
    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        return
    if Path(sys.executable).resolve() == venv_py.resolve():
        return
    os.environ["MAG_BB_VENV_REEXEC"] = "1"
    os.execv(str(venv_py), [str(venv_py), *sys.argv])


_reexec_in_venv()

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    from botbowl.web import server  # noqa: E402
except ModuleNotFoundError:
    print(
        "Brak pakietu botbowl. Użyj Pythona z venv projektu:\n"
        f"  {ROOT / '.venv' / 'Scripts' / 'python.exe'} scripts/serve_hybrid_demo.py",
        file=sys.stderr,
    )
    raise SystemExit(1) from None

from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from tune_hybrid_sweep import PIN_PATH, apply_variant  # noqa: E402

DEFAULT_CFG = "exec_split_pick_jepa_max"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default=DEFAULT_CFG)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()

    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    try:
        apply_variant(args.cfg)
        register_all()
        bots = __import__("botbowl").list_bots()
        if "formation-hybrid-jepa" not in bots:
            log("Ostrzeżenie: formation-hybrid-jepa nie w rejestrze botów")
        log(
            f"Bot Bowl web: cfg={args.cfg} | http://{args.host}:{args.port} | "
            "wybierz bot formation-hybrid-jepa"
        )
        server.start_server(
            debug=True,
            use_reloader=False,
            port=args.port,
            host=args.host,
        )
        return 0
    finally:
        if pin_backup is not None:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
