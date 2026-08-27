"""Raport: formation-jepa-dref vs drefsante (+ opcjonalnie baseline)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.loaders import load_drefsante, load_formation_baseline  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.eval.thesis_tables import latex_table, markdown_table, report_caption  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402


def _row(agent_id: str, opponent, games: int) -> dict:
    agent = make_bot(agent_id)
    summary = run_matchup(agent, opponent, games=games)
    w, d, l = summary.home_wins, summary.draws, summary.away_wins
    return {
        "agent": agent_id,
        "opponent": opponent.name,
        "games": summary.games,
        "wins": w,
        "draws": d,
        "losses": l,
        "tds_for": summary.home_tds,
        "tds_against": summary.away_tds,
        "td_diff": summary.home_tds - summary.away_tds,
        "cas_for": summary.home_cas_inflicted,
        "cas_against": summary.away_cas_inflicted,
        "points": 3 * w + d,
        "opp_points": 3 * l + d,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=12)
    p.add_argument("--out", type=Path, default=ROOT / "runs/eval/dref_vs_drefsante.json")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--skip-baseline", action="store_true")
    args = p.parse_args()
    if args.games % 2 != 0:
        print("Blad: --games musi byc parzyste")
        return 1

    ckpt = resolve_jepa_checkpoint(args.checkpoint)
    load_drefsante()
    load_formation_baseline()
    dref = make_bot("drefsante")

    rows = [_row("formation-jepa-dref", dref, args.games)]
    if not args.skip_baseline:
        rows.append(_row("formation-baseline", dref, args.games))

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "games_default": args.games,
        "agent": "formation-jepa-dref",
        "matchups": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Checkpoint: {ckpt.parent.name}\n")
    for r in rows:
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        print(
            f"{r['agent']:<22} vs {r['opponent']:<22} "
            f"W-D-L={wdl}  pkt={r['points']} vs {r['opp_points']}"
        )

    md = args.out.with_suffix(".md")
    tex = args.out.with_suffix(".tex")
    header = f"<!-- {report['created_at']} | {ckpt.parent.name} | games={args.games} -->\n\n"
    md.write_text(header + markdown_table(rows), encoding="utf-8")
    tex.write_text(
        latex_table(
            rows,
            caption=report_caption(report),
            label="tab:dref-vs-drefsante",
        ),
        encoding="utf-8",
    )
    print(f"\nZapisano -> {args.out}")
    print(f"MD -> {md}  TeX -> {tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
