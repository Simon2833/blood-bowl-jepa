"""Drabinka środowiska drefsante: jeden proces vs świeży subprocess na parę.

Porównuje TD (score_a) i PktT. Legacy PktT liczone z tych samych outcomes (audyt #42).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PAIRS = (
    ("random", "scripted"),
    ("scripted", "drefsante"),
    ("formation-jepa-tour", "scripted"),
    ("formation-jepa-tour", "drefsante"),
)


def _pkt(w: int, d: int) -> int:
    return 3 * w + d


def _legacy_pkt(outcomes) -> tuple[int, int]:
    hw = aw = dr = 0
    for i, o in enumerate(outcomes):
        if i % 2 == 0:
            if o.result == "W":
                hw += 1
            elif o.result == "L":
                aw += 1
            else:
                dr += 1
        else:
            if o.result == "L":
                hw += 1
            elif o.result == "W":
                aw += 1
            else:
                dr += 1
    return _pkt(hw, dr), _pkt(aw, dr)


def play_pair(agent_a_id: str, agent_b_id: str, games: int) -> dict:
    from mag_bb.bots.registry import make_bot
    from mag_bb.match import run_games

    a = make_bot(agent_a_id)
    b = make_bot(agent_b_id)
    outcomes = run_games(a, b, games=games, verbose=False, quiet=True)
    w = sum(1 for o in outcomes if o.result == "W")
    d = sum(1 for o in outcomes if o.result == "D")
    losses = games - w - d
    td_a = sum(o.score_a for o in outcomes) / games
    td_b = sum(o.score_b for o in outcomes) / games
    leg_a, leg_b = _legacy_pkt(outcomes)
    return {
        "agent_a": agent_a_id,
        "agent_b": agent_b_id,
        "games": games,
        "a_wdl": [w, d, losses],
        "fixed_pkt_a": _pkt(w, d),
        "fixed_pkt_b": _pkt(losses, d),
        "legacy_pkt_a": leg_a,
        "legacy_pkt_b": leg_b,
        "td_avg_a": round(td_a, 3),
        "td_avg_b": round(td_b, 3),
    }


def play_pair_subprocess(agent_a_id: str, agent_b_id: str, games: int) -> dict:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--a",
        agent_a_id,
        "--b",
        agent_b_id,
        "--games",
        str(games),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    marker = "DIAG_JSON:"
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith(marker)), None)
    if proc.returncode != 0 or line is None:
        return {
            "agent_a": agent_a_id,
            "agent_b": agent_b_id,
            "games": games,
            "error": (proc.stderr or proc.stdout)[-2000:],
            "returncode": proc.returncode,
        }
    return json.loads(line[len(marker) :])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--a", default="")
    p.add_argument("--b", default="")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "diag_dref_environment.json",
    )
    p.add_argument("--skip-subprocess", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        print("--games parzyste", file=sys.stderr)
        return 1
    if args.worker:
        row = play_pair(args.a, args.b, args.games)
        print("DIAG_JSON:" + json.dumps(row), flush=True)
        return 0

    in_process = []
    print(f"=== tryb A: jeden proces, {args.games}g/parę ===", flush=True)
    for a, b in PAIRS:
        print(f"  {a} vs {b}", flush=True)
        row = play_pair(a, b, args.games)
        in_process.append(row)
        print(
            f"    fixed {row['fixed_pkt_a']}:{row['fixed_pkt_b']} "
            f"TD {row['td_avg_a']}:{row['td_avg_b']} legacy {row['legacy_pkt_a']}:{row['legacy_pkt_b']}",
            flush=True,
        )

    subprocess_rows = []
    if not args.skip_subprocess:
        print(f"=== tryb B: subprocess / para ===", flush=True)
        for a, b in PAIRS:
            print(f"  {a} vs {b}", flush=True)
            row = play_pair_subprocess(a, b, args.games)
            subprocess_rows.append(row)
            if "error" in row:
                print(f"    ERROR {row.get('returncode')}", flush=True)
            else:
                print(
                    f"    fixed {row['fixed_pkt_a']}:{row['fixed_pkt_b']} "
                    f"TD {row['td_avg_a']}:{row['td_avg_b']}",
                    flush=True,
                )

    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games_per_pair": args.games,
        "in_process": in_process,
        "subprocess": subprocess_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Zapisano {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
