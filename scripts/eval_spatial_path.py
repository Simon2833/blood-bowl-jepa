"""Ścieżka nosiciela spatial JEPA kontra scripted i pin.

Dwudziestka decyduje, gdy |pkt| >= 6. Bliżej jest druga dwudziestka.
Drefsante tylko gdy python nie jest jasną porażką z obu, jedna JVM.
Pin i CHECKPOINT_SCRIPTED bez zmian.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.spatial_tour import make_spatial_bot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_games  # noqa: E402

OUT = ROOT / "runs" / "eval" / "spatial_path_mark_20g.json"
CKPT = ROOT / "runs" / "jepa" / "spatial_selfplay" / "g72" / "train" / "best.pt"
GAMES = 20
CLEAR = 6
OPPONENTS = ("scripted", "formation-jepa-tour")


def log(msg: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def _pkt(wins: int, draws: int) -> int:
    return 3 * wins + draws


def _java_running() -> bool:
    probe = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq java.exe", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "java.exe" in (probe.stdout or "").lower()


def _load() -> dict:
    if OUT.is_file():
        try:
            payload = json.loads(OUT.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    else:
        payload = {}
    payload.setdefault("created_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    payload["games"] = GAMES
    payload["clear_gap"] = CLEAR
    payload["checkpoint"] = str(CKPT)
    payload["pin_untouched"] = True
    payload.setdefault("rows", [])
    return payload


def _save(payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _done(payload: dict, row_id: str) -> bool:
    return any(row.get("id") == row_id and row.get("complete") for row in payload["rows"])


def _path_stats(agent) -> dict:
    ball = getattr(agent, "ball_stats", None)
    if not isinstance(ball, dict):
        return {}
    return {
        "path_calls": int(ball.get("path_calls", 0)),
        "path_taken": int(ball.get("path_taken", 0)),
        "path_none": int(ball.get("path_none", 0)),
        "path_mark_calls": int(ball.get("path_mark_calls", 0)),
        "path_mark_taken": int(ball.get("path_mark_taken", 0)),
        "path_mark_none": int(ball.get("path_mark_none", 0)),
        "path_best": round(float(ball.get("path_best", 0.0)), 3),
    }


def _series(agent_a, agent_b, label: str) -> dict:
    t0 = time.perf_counter()
    outcomes = run_games(
        agent_a,
        agent_b,
        games=GAMES,
        verbose=False,
        quiet=True,
        progress_prefix=label,
    )
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    losses = GAMES - wins - draws
    td_a = sum(o.score_a for o in outcomes) / GAMES
    td_b = sum(o.score_b for o in outcomes) / GAMES
    pkt_a = _pkt(wins, draws)
    pkt_b = _pkt(losses, draws)
    row = {
        "wdl": [wins, draws, losses],
        "td": [round(td_a, 3), round(td_b, 3)],
        "pkt": [pkt_a, pkt_b],
        "margin": pkt_a - pkt_b,
        "seconds": round(time.perf_counter() - t0, 1),
        "path": _path_stats(agent_a),
    }
    log(
        f"WYNIK {label}: {td_a:.2f}:{td_b:.2f} ({wins}-{draws}-{losses}) "
        f"pkt {pkt_a}:{pkt_b} path {row['path']}"
    )
    return row


def _matchup(payload: dict, row_id: str, right: str, builder) -> dict | None:
    if _done(payload, row_id):
        log(f"juz jest {row_id}")
        for row in payload["rows"]:
            if row.get("id") == row_id:
                return row
        return None
    log(f"=== {row_id} ===")
    series = []
    agent_a, agent_b = builder()
    series.append(_series(agent_a, agent_b, f"{row_id} seria 1"))
    if abs(series[0]["margin"]) < CLEAR:
        log(f"{row_id} roznica {series[0]['margin']} pkt, druga dwudziestka")
        agent_a, agent_b = builder()
        series.append(_series(agent_a, agent_b, f"{row_id} seria 2"))
    row = {
        "id": row_id,
        "right": right,
        "complete": True,
        "series": series,
    }
    payload["rows"].append(row)
    _save(payload)
    return row


def _ahead(series: dict) -> bool:
    wins, _draws, losses = series["wdl"]
    if wins > losses:
        return True
    if wins == losses and series["td"][0] > series["td"][1]:
        return True
    return False


def _clear_loss(row: dict) -> bool:
    series = row["series"]
    if len(series) == 1 and series[0]["margin"] <= -CLEAR:
        return True
    return series and not any(_ahead(item) for item in series)


def main() -> int:
    if not CKPT.is_file():
        log(f"Brak {CKPT}")
        return 1
    payload = _load()
    _save(payload)
    rows = []
    for opponent in OPPONENTS:
        row = _matchup(
            payload,
            f"g72-path-vs-{opponent}",
            opponent,
            lambda opponent=opponent: (
                make_spatial_bot("spatial-path", CKPT),
                make_bot(opponent),
            ),
        )
        if row is not None:
            rows.append(row)
    if not rows or all(_clear_loss(row) for row in rows):
        log("python jasna porazka, drefsante pominiety")
        payload["drefsante_skipped"] = "python clear loss"
        _save(payload)
        log("KONIEC")
        return 0
    if _java_running():
        log("java.exe juz dziala, drefsante pominiety")
        payload["drefsante_skipped"] = "java.exe already running"
        _save(payload)
        log("KONIEC")
        return 2
    log("Drefsante: jedna JVM, kontrola pinu i sciezka")
    _matchup(
        payload,
        "tour-vs-drefsante",
        "drefsante",
        lambda: (make_bot("formation-jepa-tour"), make_bot("drefsante")),
    )
    _matchup(
        payload,
        "g72-path-vs-drefsante",
        "drefsante",
        lambda: (make_spatial_bot("spatial-path-dref", CKPT), make_bot("drefsante")),
    )
    log("KONIEC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
