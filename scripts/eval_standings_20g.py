"""Tabela RR: kanon turnieju plus obecne wyjście ze strefy.

20 meczów na parę. Drefsante na końcu, jedna JVM.
Pin i CHECKPOINT_SCRIPTED bez zmian. spatial-zone nie wchodzi do rejestru pinu.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.spatial_tour import make_spatial_bot  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.eval.ablation import BotStats, build_ranking, print_ranking  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402

GAMES = 20
OUT = ROOT / "runs" / "eval" / "standings_20g.json"
CKPT = ROOT / "runs" / "jepa" / "spatial_selfplay" / "g72" / "train" / "best.pt"
ZONE = "spatial-zone"
CORE = (
    "scripted",
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-tour",
    ZONE,
)


def log(msg: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def _java_running() -> bool:
    probe = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq java.exe", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "java.exe" in (probe.stdout or "").lower()


def _points(wins: int, draws: int) -> int:
    return 3 * wins + draws


def _make(bot_id: str):
    if bot_id == ZONE:
        return make_spatial_bot(ZONE, CKPT)
    return make_bot(bot_id)


def _pair_key(a: str, b: str) -> str:
    return f"{a}__{b}"


def _load() -> dict:
    if OUT.is_file():
        try:
            payload = json.loads(OUT.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    else:
        payload = {}
    payload.setdefault("created_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    payload["games_per_pair"] = GAMES
    payload["checkpoint"] = str(CKPT)
    payload["pin_untouched"] = True
    payload["note"] = "spatial-zone: g72, wyjscie ze strefy, blok w znacznika zostaje"
    payload.setdefault("pairs", [])
    return payload


def _save(payload: dict, stats: dict[str, BotStats]) -> None:
    payload["ranking"] = build_ranking(stats)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _done(payload: dict) -> set[str]:
    return {row["id"] for row in payload["pairs"] if row.get("complete")}


def _rebuild(payload: dict, bots: list[str]) -> dict[str, BotStats]:
    stats = {bot: BotStats(bot_id=bot) for bot in bots}
    for row in payload["pairs"]:
        if not row.get("complete"):
            continue
        a, b = row["a"], row["b"]
        sa, sb = stats[a], stats[b]
        sa.wins += row["a_wins"]
        sb.wins += row["b_wins"]
        sa.losses += row["b_wins"]
        sb.losses += row["a_wins"]
        sa.draws += row["draws"]
        sb.draws += row["draws"]
        n = row["games"]
        sa.games += n
        sb.games += n
        sa.tds_for += row["a_tds"] * n
        sb.tds_for += row["b_tds"] * n
        sa.tds_against += row["b_tds"] * n
        sb.tds_against += row["a_tds"] * n
        sa.points += _points(row["a_wins"], row["draws"])
        sb.points += _points(row["b_wins"], row["draws"])
    return stats


def _play(a: str, b: str) -> dict:
    summary = run_matchup(_make(a), _make(b), games=GAMES, quiet=True)
    return {
        "id": _pair_key(a, b),
        "a": a,
        "b": b,
        "complete": True,
        "games": summary.games,
        "a_wins": summary.home_wins,
        "b_wins": summary.away_wins,
        "draws": summary.draws,
        "a_tds": round(summary.home_tds, 3),
        "b_tds": round(summary.away_tds, 3),
        "a_points": _points(summary.home_wins, summary.draws),
        "b_points": _points(summary.away_wins, summary.draws),
    }


def main() -> int:
    if not CKPT.is_file():
        log(f"Brak {CKPT}")
        return 1
    bots = list(CORE) + ["drefsante"]
    python_pairs = list(combinations(CORE, 2))
    dref_pairs = [(bot, "drefsante") for bot in CORE]
    payload = _load()
    done = _done(payload)
    stats = _rebuild(payload, bots)
    _save(payload, stats)
    log(f"RR {len(bots)} botow, {len(python_pairs) + len(dref_pairs)} par, {GAMES} meczy")
    for i, (a, b) in enumerate(python_pairs, start=1):
        key = _pair_key(a, b)
        if key in done:
            log(f"juz jest {a} vs {b}")
            continue
        log(f"[{i}/{len(python_pairs)}] {a} vs {b}")
        row = _play(a, b)
        payload["pairs"].append(row)
        stats = _rebuild(payload, bots)
        _save(payload, stats)
        log(
            f"WYNIK {a} vs {b}: {row['a_tds']:.2f}:{row['b_tds']:.2f} "
            f"({row['a_wins']}-{row['draws']}-{row['b_wins']}) pkt {row['a_points']}:{row['b_points']}"
        )
    if _java_running() and not all(_pair_key(a, b) in done for a, b in dref_pairs):
        log("java.exe juz dziala, drefsante pominiety")
        payload["drefsante_skipped"] = "java.exe already running"
        _save(payload, stats)
        print_ranking(stats)
        log("KONIEC")
        return 2
    for i, (a, b) in enumerate(dref_pairs, start=1):
        key = _pair_key(a, b)
        if key in done:
            log(f"juz jest {a} vs {b}")
            continue
        log(f"[dref {i}/{len(dref_pairs)}] {a} vs {b}")
        row = _play(a, b)
        payload["pairs"].append(row)
        stats = _rebuild(payload, bots)
        _save(payload, stats)
        log(
            f"WYNIK {a} vs {b}: {row['a_tds']:.2f}:{row['b_tds']:.2f} "
            f"({row['a_wins']}-{row['draws']}-{row['b_wins']}) pkt {row['a_points']}:{row['b_points']}"
        )
    print_ranking(stats)
    log("KONIEC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
