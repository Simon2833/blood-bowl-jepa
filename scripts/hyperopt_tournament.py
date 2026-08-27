"""Round-robin: domyślny formation-jepa vs top-3 configów z hyperopt (sweep)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import botbowl  # noqa: E402

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer  # noqa: E402
from itertools import combinations  # noqa: E402

from mag_bb.eval.ablation import (  # noqa: E402
    BotStats,
    EvalReport,
    PairResult,
    build_ranking,
    print_ranking,
)
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402

HYPEROPT_JSON = ROOT / "runs" / "eval" / "hyperopt_jepa_agent.json"
DEFAULT_CKPT = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"

DEFAULT_CFG = {
    "pick_mode": "tie_break",
    "delta_override": 0.020,
    "proxy_steps": 3,
    "top_k": 3,
    "max_formation_moves": 1,
    "min_path_prob": 0.33,
    "blend_weight": 0.75,
}


def _formation_step_proxy(self, game):
    import mag_bb.agents.jepa_scorer as js

    old = js.PROXY_STEPS
    js.PROXY_STEPS = self.PROXY_STEPS_CFG
    try:
        return FormationJepaBot._formation_step(self, game)
    finally:
        js.PROXY_STEPS = old


def _make_variant_class(bot_id: str, label: str) -> type[FormationJepaBot]:
    return type(
        f"FormationJepa_{bot_id.replace('-', '_')}",
        (FormationJepaBot,),
        {
            "BOT_ID": bot_id,
            "LABEL": label,
            "_formation_step": _formation_step_proxy,
        },
    )


def _register_variant(cls: type[FormationJepaBot], ckpt: Path, cfg: dict) -> None:
    cls.CHECKPOINT = str(ckpt)
    cls.TOP_K = int(cfg["top_k"])
    cls.DELTA_OVERRIDE = float(cfg["delta_override"])
    cls.PICK_MODE = str(cfg["pick_mode"])
    cls.BLEND_WEIGHT = float(cfg.get("blend_weight", 0.75))
    cls.MAX_FORMATION_MOVES = int(cfg["max_formation_moves"])
    cls.MIN_PATH_PROB = float(cfg["min_path_prob"])
    cls.PROXY_STEPS_CFG = int(cfg["proxy_steps"])
    clear_jepa_scorer_cache()
    get_jepa_scorer(cls.CHECKPOINT)
    if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
        botbowl.register_bot(cls.BOT_ID, cls)


def _load_top3(hyperopt_path: Path) -> list[dict]:
    data = json.loads(hyperopt_path.read_text(encoding="utf-8"))
    top = data.get("top_by_points") or []
    return top[:3]


def register_tournament_bots(
    ckpt: Path,
    hyperopt_path: Path,
) -> list[tuple[str, str, dict]]:
    """Zwraca [(bot_id, label, config), ...] — 4 warianty."""
    variants: list[tuple[str, str, dict]] = [
        ("jepa-default", "oryginal delta=0.020", DEFAULT_CFG),
    ]
    for i, row in enumerate(_load_top3(hyperopt_path), 1):
        cid = row["config_id"][:8]
        sweep = f"{row['points']}:{row['opp_points']}"
        variants.append(
            (f"jepa-ho{i}", f"hyperopt #{i} ({cid}, sweep {sweep})", row["config"]),
        )

    for bot_id, label, cfg in variants:
        cls = _make_variant_class(bot_id, label)
        _register_variant(cls, ckpt, cfg)

    return variants


def _points(w: int, d: int) -> int:
    return 3 * w + d


def run_tournament(
    *,
    games: int,
    bot_ids: list[str],
    quiet: bool,
) -> tuple[dict[str, BotStats], list[PairResult]]:
    stats = {b: BotStats(bot_id=b) for b in bot_ids}
    pairs: list[PairResult] = []

    for a, b in combinations(bot_ids, 2):
        log(f"Mecze: {a} vs {b} ({games} gier)...")
        agent_a = botbowl.make_bot(a)
        agent_b = botbowl.make_bot(b)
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
            f"td {summary.home_tds:.1f}:{summary.away_tds:.1f}"
        )

    return stats, pairs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=4, help="Mecze na parę (parzyste)")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--hyperopt", type=Path, default=HYPEROPT_JSON)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "hyperopt_tournament.json",
    )
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        print("Błąd: --games musi być parzyste")
        return 1
    if not args.hyperopt.is_file():
        print(f"Brak wyników hyperopt: {args.hyperopt}")
        return 1

    ckpt = resolve_jepa_checkpoint(args.checkpoint)
    variants = register_tournament_bots(ckpt, args.hyperopt)
    bot_ids = [v[0] for v in variants]

    print(f"Turniej hyperopt | ckpt={ckpt.parent.name} | {args.games} meczy/para\n")
    for bot_id, label, cfg in variants:
        print(
            f"  {bot_id:<14} {label}  "
            f"delta={cfg['delta_override']} mode={cfg['pick_mode']} "
            f"proxy={cfg['proxy_steps']} top_k={cfg['top_k']}"
        )
    print()

    stats, pairs = run_tournament(games=args.games, bot_ids=bot_ids, quiet=args.quiet)
    print_ranking(stats)

    configs = {v[0]: {"label": v[1], "config": v[2]} for v in variants}
    report = EvalReport(
        created_at=datetime.now().isoformat(timespec="seconds"),
        games_per_pair=args.games,
        bots=bot_ids,
        pairs=pairs,
        ranking=build_ranking(stats),
    )
    out_data = report.to_dict()
    out_data["checkpoint"] = str(ckpt).replace("\\", "/")
    out_data["hyperopt_source"] = str(args.hyperopt).replace("\\", "/")
    out_data["bot_configs"] = configs
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
