"""Raport ewaluacji pod pracę: formation-jepa (+ opcjonalnie baseline) vs boty referencyjne."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.bots.loaders import load_drefsante, load_formation_baseline, load_scripted  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.eval.thesis_tables import latex_table, markdown_table, report_caption  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=12, help="Mecze na parę (parzyste)")
    p.add_argument(
        "--drefsante-games",
        type=int,
        default=4,
        help="Mecze vs drefsante (wolny Java)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "thesis_report.json",
    )
    p.add_argument("--skip-drefsante", action="store_true")
    p.add_argument(
        "--no-baseline-reference",
        action="store_true",
        help="Pomiń baseline vs scripted/drefsante (punkt odniesienia)",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint JEPA (domyślnie BEST_CHECKPOINT lub najnowszy)",
    )
    p.add_argument(
        "--export-md",
        type=Path,
        default=None,
        help="Zapisz tabelę Markdown (domyślnie <out>.md)",
    )
    return p.parse_args()


def _match_row(agent, opponent, games: int, *, agent_id: str) -> dict:
    summary = run_matchup(agent, opponent, games=games)
    wins, draws, losses = summary.home_wins, summary.draws, summary.away_wins
    return {
        "agent": agent_id,
        "opponent": opponent.name,
        "games": summary.games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "tds_for": summary.home_tds,
        "tds_against": summary.away_tds,
        "td_diff": summary.home_tds - summary.away_tds,
        "cas_for": summary.home_cas_inflicted,
        "cas_against": summary.away_cas_inflicted,
        "points": 3 * wins + draws,
        "opp_points": 3 * losses + draws,
    }


def _print_table(rows: list[dict]) -> None:
    print(f"{'Agent':<22} {'vs':<22} {'W-D-L':>9} {'Pkt':>5} {'TD':>9}")
    print("-" * 72)
    for r in rows:
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        td = f"{r['tds_for']:.1f}:{r['tds_against']:.1f}"
        print(
            f"{r['agent']:<22} {r['opponent']:<22} {wdl:>9} {r['points']:>5} {td:>9}"
        )


def _markdown_table(rows: list[dict]) -> str:
    return markdown_table(rows)


def _latex_table(rows: list[dict], report: dict) -> str:
    label = "tab:eval-" + report.get("created_at", "report").replace(":", "").replace("-", "")
    return latex_table(rows, caption=report_caption(report), label=label)


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0 or args.drefsante_games % 2 != 0:
        print("Blad: liczba meczy musi byc parzysta")
        return 1

    ckpt = resolve_jepa_checkpoint(args.checkpoint)
    FormationJepaBot.register_bot(ckpt)
    jepa = FormationJepaBot()

    load_formation_baseline()
    load_scripted()
    baseline = make_bot("formation-baseline")
    scripted = make_bot("scripted")

    rows: list[dict] = []
    rows.append(_match_row(jepa, baseline, args.games, agent_id="formation-jepa"))
    rows.append(_match_row(jepa, scripted, args.games, agent_id="formation-jepa"))

    if not args.no_baseline_reference:
        rows.append(_match_row(baseline, scripted, args.games, agent_id="formation-baseline"))

    if not args.skip_drefsante:
        load_drefsante()
        dref = make_bot("drefsante")
        rows.append(
            _match_row(jepa, dref, args.drefsante_games, agent_id="formation-jepa")
        )
        if not args.no_baseline_reference:
            rows.append(
                _match_row(
                    baseline, dref, args.drefsante_games, agent_id="formation-baseline"
                )
            )

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "delta_override": FormationJepaBot.DELTA_OVERRIDE,
        "games_default": args.games,
        "drefsante_games": args.drefsante_games,
        "matchups": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Checkpoint: {ckpt.parent.name}  delta={FormationJepaBot.DELTA_OVERRIDE}\n")
    _print_table(rows)

    md_path = args.export_md
    if md_path is None:
        md_path = args.out.with_suffix(".md")
    elif md_path.is_dir():
        md_path = args.out.with_suffix(".md")
    header = (
        f"<!-- {report['created_at']} | checkpoint {ckpt.parent.name} | "
        f"games={args.games} -->\n\n"
    )
    md_path.write_text(header + _markdown_table(rows), encoding="utf-8")
    tex_path = args.out.with_suffix(".tex")
    tex_path.write_text(_latex_table(rows, report), encoding="utf-8")
    print(f"\nZapisano -> {args.out}")
    print(f"Tabela MD -> {md_path}")
    print(f"Tabela TeX -> {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
