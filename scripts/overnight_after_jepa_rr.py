"""Po turnieju jepa vs tour: pin albo trening, żeby noc nie stała.

Nie rusza CHECKPOINT_SCRIPTED. Drugi turniej startuje dopiero, gdy pierwszy proces zniknie.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "runs" / "eval" / "tournament_v1_jepa_vs_tour_50g.json"
SECOND = ROOT / "runs" / "eval" / "tournament_v1_tour_both_sides_50g.json"
PIN = ROOT / "runs" / "eval" / "tour_gate_config.json"
PIN_BACKUP = ROOT / "runs" / "eval" / "tour_gate_config.pre_both_sides.json"
DECISION = ROOT / "runs" / "eval" / "overnight_20261103_decision.json"
LOG = ROOT / "runs" / "eval" / "overnight_20261103.log"
V1 = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"
PY = ROOT / ".venv" / "Scripts" / "python.exe"

POLL_SEC = 60
WAIT_HOURS = 5


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake() -> None:
    import ctypes

    es_continuous = 0x80000000
    es_system_required = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    log("Blokada uśpienia włączona na czas tego procesu")


def tournament_running() -> bool:
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | "
            "Select-Object -ExpandProperty CommandLine",
        ],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    return "eval_tournament.py" in (proc.stdout or "")


def wait_for_first() -> bool:
    deadline = time.monotonic() + WAIT_HOURS * 3600
    while time.monotonic() < deadline:
        if FIRST.is_file() and not tournament_running():
            log(f"Pierwszy turniej skończony: {FIRST.name}")
            return True
        if FIRST.is_file():
            log("JSON jest, proces turnieju jeszcze żyje")
        else:
            log("Czekam na pierwszy turniej")
        time.sleep(POLL_SEC)
    log("Timeout czekania na pierwszy turniej")
    return False


def ranking_row(payload: dict, bot_id: str) -> dict | None:
    for row in payload.get("ranking", []):
        if row.get("bot_id") == bot_id:
            return row
    return None


def jepa_beats_tour(payload: dict) -> tuple[bool, dict]:
    jepa = ranking_row(payload, "formation-jepa")
    tour = ranking_row(payload, "formation-jepa-tour")
    if jepa is None or tour is None:
        return False, {"reason": "brak wiersza w rankingu"}
    info = {
        "jepa_points": jepa["points"],
        "jepa_tds": jepa["tds_for"],
        "tour_points": tour["points"],
        "tour_tds": tour["tds_for"],
        "jepa_place": next(
            i for i, row in enumerate(payload["ranking"], start=1) if row["bot_id"] == "formation-jepa"
        ),
    }
    ok = (
        info["jepa_place"] == 1
        and info["jepa_points"] > info["tour_points"] + 3
        and info["jepa_tds"] >= info["tour_tds"]
    )
    info["adopt"] = ok
    return ok, info


def adopt_pin() -> None:
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    if not PIN_BACKUP.is_file():
        PIN_BACKUP.write_text(json.dumps(pin, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pin["offense_only"] = False
    pin["min_path_prob"] = 0.33
    pin["noop_gate"] = False
    pin["note"] = (
        "Noc 2026-11-03: formation-jepa wygrało RR 50g. "
        "Tour gra formacje w ataku i obronie, ścieżka 0.33, bez bramki noop."
    )
    pin["adopted_at"] = datetime.now().isoformat(timespec="seconds")
    PIN.write_text(json.dumps(pin, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log("Pin tour: offense_only=false, path=0.33, noop_gate=false")


def revert_pin() -> None:
    if PIN_BACKUP.is_file():
        PIN.write_text(PIN_BACKUP.read_text(encoding="utf-8"), encoding="utf-8")
        log("Pin tour przywrócony z kopii")


def run_tournament(out: Path) -> int:
    cmd = [
        str(PY),
        "-u",
        str(ROOT / "scripts" / "eval_tournament.py"),
        "--games",
        "50",
        "--quiet",
        "--out",
        str(out),
    ]
    log("Start confirm: " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT)
    log(f"Confirm exit {proc.returncode}")
    return proc.returncode


def run_train() -> int:
    if not V1.is_file():
        log(f"Brak v1, trening pominięty: {V1}")
        return 1
    cmd = [
        str(PY),
        "-u",
        str(ROOT / "scripts" / "train_jepa.py"),
        "--data",
        str(ROOT / "data" / "jepa" / "transitions"),
        "--exclude-random",
        "--prefer-substr",
        "drefsante",
        "--max-shards",
        "40",
        "--epochs",
        "40",
        "--patience",
        "8",
        "--resume",
        str(V1),
        "--out",
        str(ROOT / "runs" / "jepa" / "overnight_from_v1"),
    ]
    log("Start treningu (pin v1 nietknięty): " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT)
    log(f"Trening exit {proc.returncode}")
    return proc.returncode


def main() -> int:
    keep_awake()
    if not wait_for_first():
        return 1
    payload = json.loads(FIRST.read_text(encoding="utf-8"))
    adopt, info = jepa_beats_tour(payload)
    decision = {"first": str(FIRST), "adopt_both_sides": adopt, **info}
    log(
        "Wynik: "
        f"jepa {info.get('jepa_points')} pkt / {info.get('jepa_tds')} TD, "
        f"tour {info.get('tour_points')} pkt / {info.get('tour_tds')} TD, "
        f"miejsce jepa {info.get('jepa_place')}, adopt={adopt}"
    )
    if adopt:
        adopt_pin()
        code = run_tournament(SECOND)
        decision["confirm_exit"] = code
        if code == 0 and SECOND.is_file():
            second = json.loads(SECOND.read_text(encoding="utf-8"))
            new_tour = ranking_row(second, "formation-jepa-tour")
            old_tour_pts = info["tour_points"]
            new_pts = None if new_tour is None else new_tour["points"]
            decision["confirm_tour_points"] = new_pts
            if new_pts is None or new_pts + 3 < old_tour_pts:
                revert_pin()
                decision["reverted"] = True
                log(f"Confirm słabszy ({new_pts} vs stare {old_tour_pts}), pin cofnięty")
            else:
                decision["reverted"] = False
                log(f"Nowy tour {new_pts} pkt, stary tour w pierwszym biegu {old_tour_pts}. Pin zostaje")
        else:
            revert_pin()
            decision["reverted"] = True
            log("Confirm nie doszedł do JSON, pin cofnięty")
    else:
        decision["reverted"] = False
        log("Pin tour bez zmiany. formation-jepa nie spełniło progu")
    decision["train_exit"] = run_train()
    DECISION.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"Zapisano {DECISION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
