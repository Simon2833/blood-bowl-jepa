"""Spatial self-play kontra paczkę python i drefsante.

Jedna JVM: drefsante startuje dopiero po pythonie, w tym samym procesie.
Dwudziestka decyduje, gdy |pkt| >= 6. Bliżej jest druga dwudziestka.
Pin turniejowy i CHECKPOINT_SCRIPTED bez zmian.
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

OUT = ROOT / "runs" / "eval" / "spatial_field_20g.json"
GAMES = 20
CLEAR = 6
CHECKPOINTS = (
    ("g72", ROOT / "runs" / "jepa" / "spatial_selfplay" / "g72" / "train" / "best.pt"),
    ("g50", ROOT / "runs" / "jepa" / "spatial_selfplay" / "g50" / "train" / "best.pt"),
    ("g21", ROOT / "runs" / "jepa" / "spatial_selfplay" / "g21" / "train" / "best.pt"),
    ("g00", ROOT / "runs" / "jepa" / "spatial_selfplay" / "g00" / "best.pt"),
)
PYTHON = (
    "formation-jepa-tour",
    "scripted",
    "formation-jepa",
    "formation-baseline",
)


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
    payload["pin_untouched"] = True
    payload["drefsante_jvm"] = "one process, after python"
    payload.setdefault("rows", [])
    return payload


def _save(payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _done(payload: dict, row_id: str) -> bool:
    return any(row.get("id") == row_id and row.get("complete") for row in payload["rows"])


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
    }
    log(
        f"WYNIK {label}: {td_a:.2f}:{td_b:.2f} ({wins}-{draws}-{losses}) "
        f"pkt {pkt_a}:{pkt_b}"
    )
    return row


def _matchup(payload: dict, row_id: str, kind: str, left: str, right: str, builder) -> None:
    if _done(payload, row_id):
        log(f"juz jest {row_id}")
        return
    log(f"=== {row_id} ===")
    series = []
    agent_a, agent_b = builder()
    series.append(_series(agent_a, agent_b, f"{row_id} seria 1"))
    if abs(series[0]["margin"]) < CLEAR:
        log(f"{row_id} roznica {series[0]['margin']} pkt, druga dwudziestka")
        agent_a, agent_b = builder()
        series.append(_series(agent_a, agent_b, f"{row_id} seria 2"))
    payload["rows"].append(
        {
            "id": row_id,
            "kind": kind,
            "left": left,
            "right": right,
            "complete": True,
            "series": series,
        }
    )
    _save(payload)


def _python_builder(tag: str, ckpt: Path, opponent: str):
    def build():
        return make_spatial_bot(f"spatial-{tag}", ckpt), make_bot(opponent)

    return build


def _dref_builder(tag: str, ckpt: Path):
    def build():
        return make_spatial_bot(f"spatial-{tag}-dref", ckpt), make_bot("drefsante")

    return build


def main() -> int:
    for _tag, ckpt in CHECKPOINTS:
        if not ckpt.is_file():
            log(f"Brak {ckpt}")
            return 1
    payload = _load()
    _save(payload)
    for tag, ckpt in CHECKPOINTS:
        for opponent in PYTHON:
            _matchup(
                payload,
                f"{tag}-vs-{opponent}",
                "python",
                tag,
                opponent,
                _python_builder(tag, ckpt, opponent),
            )
    if _java_running():
        log("java.exe juz dziala, drefsante pominiety")
        payload["drefsante_skipped"] = "java.exe already running"
        _save(payload)
        log("KONIEC")
        return 2
    log("Drefsante: jedna JVM, kontrola pinu i cztery checkpointy")
    _matchup(
        payload,
        "tour-vs-drefsante",
        "drefsante",
        "formation-jepa-tour",
        "drefsante",
        lambda: (make_bot("formation-jepa-tour"), make_bot("drefsante")),
    )
    for tag, ckpt in CHECKPOINTS:
        _matchup(
            payload,
            f"{tag}-vs-drefsante",
            "drefsante",
            tag,
            "drefsante",
            _dref_builder(tag, ckpt),
        )
    log("KONIEC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
