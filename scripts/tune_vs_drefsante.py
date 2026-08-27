"""Tune agenta JEPA vs drefsante — sweep trybów wyboru formacji."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.agents.formation_jepa_dref import FormationJepaDrefBot  # noqa: E402
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache  # noqa: E402
from mag_bb.bots.loaders import load_drefsante  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8, help="Mecze na wariant (parzyste)")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def _eval_bot(agent, dref, games: int) -> dict:
    s = run_matchup(agent, dref, games=games)
    pts = s.home_wins * 3 + s.draws
    return {
        "wins": s.home_wins,
        "draws": s.draws,
        "losses": s.away_wins,
        "points": pts,
        "opp_points": s.away_wins * 3 + s.draws,
        "td_diff": s.home_tds - s.away_tds,
    }


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        print("Blad: --games musi byc parzyste")
        return 1

    ckpt = resolve_jepa_checkpoint(pin="best")
    load_drefsante()
    dref = make_bot("drefsante")

    variants: list[tuple[str, type, dict]] = [
        ("jepa-default", FormationJepaBot, {}),
        (
            "jepa-blend-w1.0",
            FormationJepaBot,
            {"pick_mode": "blend", "blend_weight": 1.0, "top_k": 6, "max_formation_moves": 2},
        ),
        (
            "jepa-blend-w1.5",
            FormationJepaBot,
            {"pick_mode": "blend", "blend_weight": 1.5, "top_k": 6, "max_formation_moves": 2},
        ),
        ("jepa-dref", FormationJepaDrefBot, {}),
        (
            "jepa-dref-blend2",
            FormationJepaDrefBot,
            {"blend_weight": 2.0, "proxy_steps": 5},
        ),
    ]

    results: list[dict] = []
    print(f"Checkpoint: {ckpt.parent.name}  games={args.games} vs drefsante\n")

    for name, cls, kw in variants:
        clear_jepa_scorer_cache()
        if cls is FormationJepaDrefBot:
            FormationJepaDrefBot.register_bot(ckpt, **kw)
            agent = FormationJepaDrefBot()
        else:
            FormationJepaBot.register_bot(ckpt, **kw)
            agent = FormationJepaBot()
        row = _eval_bot(agent, dref, args.games)
        row["variant"] = name
        row["config"] = kw
        results.append(row)
        wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
        print(
            f"{name:<20} W-D-L={wdl}  pkt={row['points']} vs {row['opp_points']}  "
            f"td_diff={row['td_diff']:+.1f}"
        )

    best = max(results, key=lambda r: (r["wins"], r["points"], r["td_diff"]))
    print(
        f"\nNajlepszy: {best['variant']}  pkt={best['points']}  "
        f"W={best['wins']} td_diff={best['td_diff']:+.1f}"
    )

    out = args.out or ROOT / "runs" / "eval" / f"tune_drefsante_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "games": args.games,
        "results": results,
        "best_variant": best["variant"],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Zapisano -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
