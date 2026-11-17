"""RR wszystkich gotowych botów. 8 meczów na parę. Pin się nie zmienia.

Zapis po każdej parze: runs/eval/tournament_full_8g.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import bot_status, make_bot  # noqa: E402
from mag_bb.eval.ablation import BotStats, PairResult, build_ranking, print_ranking  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402

GAMES = 8
OUT = ROOT / "runs" / "eval" / "tournament_full_8g.json"
BOTS = (
    "random",
    "scripted",
    "formation-baseline",
    "formation-conservative",
    "formation-gen",
    "formation-gen-jepa",
    "formation-jepa",
    "formation-jepa-tour",
    "formation-jepa-dref",
    "formation-hybrid-jepa",
    "formation-hybrid-template-jepa",
    "mimicbot",
    "prob-ev",
    "two-ply",
    "jepa-decide",
    "drefsante",
)


def _ready(bot_id: str) -> bool:
    st = bot_status(bot_id)
    return "gotowy" in st or "java OK" in st


def _points(w: int, d: int) -> int:
    return 3 * w + d


def _dump(bots: list[str], pairs: list[PairResult], stats: dict[str, BotStats], done: int, total: int) -> None:
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games_per_pair": GAMES,
        "bots": bots,
        "pairs_done": done,
        "pairs_total": total,
        "pairs": [p.to_dict() for p in pairs],
        "ranking": build_ranking(stats),
        "protocol": "tournament_full_8g",
        "pin": "formation-jepa-tour v1, klin, strefa",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    bots = [b for b in BOTS if _ready(b)]
    missing = [b for b in BOTS if b not in bots]
    if missing:
        log("Pominięte, niegotowe: " + ", ".join(missing))
    if len(bots) < 2:
        log("Za mało botów")
        return 1
    pair_list = list(combinations(bots, 2))
    stats = {b: BotStats(bot_id=b) for b in bots}
    pairs: list[PairResult] = []
    log(f"RR {len(bots)} botów, {len(pair_list)} par, {GAMES} meczów")
    for i, (a, b) in enumerate(pair_list, start=1):
        log(f"[{i}/{len(pair_list)}] {a} vs {b}")
        try:
            summary = run_matchup(make_bot(a), make_bot(b), games=GAMES, quiet=True)
        except Exception as exc:
            log(f"  PARA PADŁA {a} vs {b}: {exc}")
            _dump(bots, pairs, stats, i, len(pair_list))
            continue
        pairs.append(PairResult.from_summary(a, b, summary))
        sa, sb = stats[a], stats[b]
        n = summary.games
        sa.wins += summary.home_wins
        sa.draws += summary.draws
        sa.losses += summary.away_wins
        sb.wins += summary.away_wins
        sb.draws += summary.draws
        sb.losses += summary.home_wins
        sa.games += n
        sb.games += n
        sa.tds_for += summary.home_tds * n
        sa.tds_against += summary.away_tds * n
        sb.tds_for += summary.away_tds * n
        sb.tds_against += summary.home_tds * n
        sa.points += _points(summary.home_wins, summary.draws)
        sb.points += _points(summary.away_wins, summary.draws)
        log(
            f"  {a} {summary.home_wins}-{summary.draws}-{summary.away_wins} {b} "
            f"td {summary.home_tds:.2f}:{summary.away_tds:.2f}"
        )
        _dump(bots, pairs, stats, i, len(pair_list))
    print_ranking(stats)
    log(f"Zapisano {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
