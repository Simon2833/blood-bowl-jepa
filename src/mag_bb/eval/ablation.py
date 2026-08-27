"""Ewaluacja meczów i ablation (W/D/L, td_diff)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Sequence

from mag_bb.bots.registry import bot_status, make_bot
from mag_bb.jepa.progress import log
from mag_bb.match import MatchSummary, run_matchup


@dataclass
class BotStats:
    bot_id: str
    points: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    tds_for: float = 0.0
    tds_against: float = 0.0
    cas_for: float = 0.0
    cas_against: float = 0.0
    games: int = 0

    @property
    def td_diff(self) -> float:
        return self.tds_for - self.tds_against

    @property
    def cas_diff(self) -> float:
        return self.cas_for - self.cas_against

    def to_dict(self) -> dict:
        d = asdict(self)
        d["td_diff"] = self.td_diff
        d["cas_diff"] = self.cas_diff
        return d


@dataclass
class PairResult:
    bot_a: str
    bot_b: str
    games: int
    a_wins: int
    b_wins: int
    draws: int
    a_tds_avg: float
    b_tds_avg: float
    a_cas_inflicted_avg: float = 0.0
    b_cas_inflicted_avg: float = 0.0

    @classmethod
    def from_summary(cls, bot_a: str, bot_b: str, summary: MatchSummary) -> PairResult:
        return cls(
            bot_a=bot_a,
            bot_b=bot_b,
            games=summary.games,
            a_wins=summary.home_wins,
            b_wins=summary.away_wins,
            draws=summary.draws,
            a_tds_avg=summary.home_tds,
            b_tds_avg=summary.away_tds,
            a_cas_inflicted_avg=summary.home_cas_inflicted,
            b_cas_inflicted_avg=summary.away_cas_inflicted,
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalReport:
    created_at: str
    games_per_pair: int
    bots: list[str]
    pairs: list[PairResult] = field(default_factory=list)
    ranking: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "created_at": self.created_at,
            "games_per_pair": self.games_per_pair,
            "bots": self.bots,
            "pairs": [p.to_dict() for p in self.pairs],
            "ranking": self.ranking,
        }


def _points(w: int, d: int) -> int:
    return 3 * w + d


def _bot_ready(bot_id: str) -> bool:
    st = bot_status(bot_id)
    return "gotowy" in st or "java OK" in st


def run_round_robin_eval(
    *,
    games: int,
    bots: Sequence[str],
    quiet: bool = False,
) -> tuple[dict[str, BotStats], list[PairResult]]:
    stats = {b: BotStats(bot_id=b) for b in bots}
    pairs: list[PairResult] = []

    for a, b in combinations(bots, 2):
        if not _bot_ready(a):
            raise RuntimeError(f"{a}: {bot_status(a)}")
        if not _bot_ready(b):
            raise RuntimeError(f"{b}: {bot_status(b)}")

        log(f"Mecze: {a} vs {b} ({games} gier)...")
        agent_a = make_bot(a)
        agent_b = make_bot(b)
        summary = run_matchup(agent_a, agent_b, games=games, quiet=quiet)
        pairs.append(PairResult.from_summary(a, b, summary))

        sa, sb = stats[a], stats[b]
        sa.wins += summary.home_wins
        sa.draws += summary.draws
        sa.losses += summary.away_wins
        sb.wins += summary.away_wins
        sb.draws += summary.draws
        sb.losses += summary.home_wins

        n = summary.games
        sa.games += n
        sb.games += n
        sa.tds_for += summary.home_tds * n
        sa.tds_against += summary.away_tds * n
        sb.tds_for += summary.away_tds * n
        sb.tds_against += summary.home_tds * n
        sa.cas_for += summary.home_cas_inflicted * n
        sa.cas_against += summary.away_cas_inflicted * n
        sb.cas_for += summary.away_cas_inflicted * n
        sb.cas_against += summary.home_cas_inflicted * n
        sa.points += _points(summary.home_wins, summary.draws)
        sb.points += _points(summary.away_wins, summary.draws)

        log(
            f"  {a} W/D/L {summary.home_wins}/{summary.draws}/{summary.away_wins} "
            f"td {summary.home_tds:.1f}:{summary.away_tds:.1f} "
            f"cas {summary.home_cas_inflicted:.1f}:{summary.away_cas_inflicted:.1f}"
        )

    return stats, pairs


def build_ranking(stats: dict[str, BotStats]) -> list[dict]:
    """Sort: pkt turniejowe → suma TD zdobytych → td_diff."""
    ranked = sorted(
        stats.values(),
        key=lambda s: (s.points, s.tds_for, s.td_diff),
        reverse=True,
    )
    return [s.to_dict() for s in ranked]


def print_ranking(stats: dict[str, BotStats]) -> None:
    ranked = build_ranking(stats)
    print("\n" + "=" * 96)
    print("RANKING: PktT=3W+D | SumTD=suma TD zdobytych | tie-break: PktT -> SumTD -> Diff")
    print("=" * 96)
    print(
        f"{'#':<3} {'Bot':<22} {'PktT':>5} {'SumTD':>6} {'W':>4} {'D':>4} {'L':>4} "
        f"{'TD-':>6} {'Diff':>6} {'CAS+':>6} {'CDiff':>6}"
    )
    print("-" * 96)
    for i, row in enumerate(ranked, 1):
        print(
            f"{i:<3} {row['bot_id']:<22} {row['points']:>5} {row['tds_for']:>6.1f} "
            f"{row['wins']:>4} {row['draws']:>4} {row['losses']:>4} "
            f"{row['tds_against']:>6.1f} {row['td_diff']:>+6.1f} "
            f"{row['cas_for']:>6.1f} {row['cas_diff']:>+6.1f}"
        )


def save_report(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


def run_ablation(
    *,
    games: int,
    bots: Sequence[str],
    out: Path | None = None,
    quiet: bool = False,
) -> EvalReport:
    stats, pairs = run_round_robin_eval(games=games, bots=bots, quiet=quiet)
    print_ranking(stats)

    report = EvalReport(
        created_at=datetime.now().isoformat(timespec="seconds"),
        games_per_pair=games,
        bots=list(bots),
        pairs=pairs,
        ranking=build_ranking(stats),
    )
    if out is not None:
        save_report(report, out)
        log(f"Zapisano raport -> {out}")
    return report
