"""Czemu pin nie bierze formacji i jak długa byłaby ścieżka, gdyby wziął.

Osiem gier kontra drefsante. Decyzja pinu bez zmian.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

OUT = ROOT / "runs" / "eval" / "formation_gate_8g.json"


def main() -> int:
    tour = make_bot("formation-jepa-tour")
    tour.gate_log = {}
    tour.gate_preview = []
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=8, quiet=True)
    preview = tour.gate_preview
    lengths = [row["path_len"] for row in preview if row["path_len"] is not None]
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": 8,
        "td_us": round(sum(o.score_a for o in outcomes) / 8, 3),
        "td_them": round(sum(o.score_b for o in outcomes) / 8, 3),
        "plans": int(tour.ball_stats.get("plans", 0)),
        "scripted_kept": int(tour.ball_stats.get("scripted_kept", 0)),
        "gate": dict(tour.gate_log),
        "preview_n": len(preview),
        "preview_carrier": sum(1 for row in preview if row["is_carrier"]),
        "preview_gfi": sum(1 for row in preview if (row["gfi"] or 0) > 0),
        "preview_below_floor": sum(1 for row in preview if row.get("below_floor")),
        "preview_path_len": {str(k): v for k, v in Counter(lengths).items()},
        "preview_path_over_3": sum(1 for n in lengths if n > 3),
    }
    offered = int(tour.gate_log.get("end_turn_slot", 0))
    queued = int(tour.gate_log.get("queued", 0))
    if offered == 0:
        payload["verdict"] = "scripted nie oddaje tury, formacja nie ma kiedy wejść"
    elif queued == 0:
        payload["verdict"] = "slot jest, bramka albo pusta ścieżka odrzuca formację"
    else:
        payload["verdict"] = "formacja wchodzi"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
