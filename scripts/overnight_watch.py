"""Odpala drabinkę ponownie, jeśli proces padnie przed końcem nocy."""
from __future__ import annotations

import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "runs" / "jepa" / "overnight_ladder" / "watch.log"
HOURS = 8.0


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + HOURS * 3600
    while time.time() < deadline:
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " launch\n")
        code = subprocess.call([str(PY), "-u", str(ROOT / "scripts" / "overnight_ladder.py")], cwd=str(ROOT))
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + f" exit {code}\n")
        if code == 0:
            subprocess.call([str(PY), "-u", str(ROOT / "scripts" / "overnight_after.py")], cwd=str(ROOT))
            return 0
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
