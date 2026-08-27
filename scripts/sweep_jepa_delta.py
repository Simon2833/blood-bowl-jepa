"""Sweep DELTA_OVERRIDE dla formation-jepa (vs scripted lub baseline)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.bots.loaders import load_formation_baseline, load_scripted  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=12, help="Mecze na wariant (parzyste)")
    p.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=[0.008, 0.010, 0.012, 0.015, 0.020, 0.030, 0.050, 999.0],
        help="999 = JEPA nigdy nie nadpisuje (≈ baseline)",
    )
    p.add_argument(
        "--opponent",
        default="scripted",
        choices=["scripted", "formation-baseline"],
        help="Bot przeciwnika",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON z wynikami (domyślnie runs/eval/delta_sweep_<ts>.json)",
    )
    return p.parse_args()


def _register_jepa(delta: float) -> None:
    FormationJepaBot.register_bot(delta_override=delta)


def _row(delta: float, summary) -> dict:
    td_diff = summary.home_tds - summary.away_tds
    pts = summary.home_wins * 3 + summary.draws
    opp_pts = summary.away_wins * 3 + summary.draws
    return {
        "delta": delta,
        "wins": summary.home_wins,
        "draws": summary.draws,
        "losses": summary.away_wins,
        "points": pts,
        "opp_points": opp_pts,
        "td_diff": td_diff,
        "tds_for": summary.home_tds,
        "tds_against": summary.away_tds,
        "win_rate": summary.home_win_rate,
    }


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        print("Blad: --games musi byc parzyste")
        return 1

    load_scripted()
    load_formation_baseline()
    opp = make_bot(args.opponent)
    ckpt = resolve_jepa_checkpoint()
    rows: list[dict] = []

    print(f"Opponent: {args.opponent}  games={args.games}  checkpoint={ckpt.parent.name}\n")

    for delta in args.deltas:
        _register_jepa(delta)
        jepa = FormationJepaBot()
        summary = run_matchup(jepa, opp, games=args.games)
        row = _row(delta, summary)
        rows.append(row)
        label = "baseline-mode" if delta >= 100 else f"{delta:.3f}"
        print(
            f"delta={label:>13}  W-D-L={row['wins']}-{row['draws']}-{row['losses']}  "
            f"pkt={row['points']}  td_diff={row['td_diff']:+.1f}"
        )

    best = max(rows, key=lambda r: (r["points"], r["td_diff"], r["win_rate"]))
    best_label = "baseline-mode" if best["delta"] >= 100 else f"{best['delta']:.3f}"
    print(
        f"\nNajlepszy: delta={best_label}  "
        f"pkt={best['points']} vs {best['opp_points']}  td_diff={best['td_diff']:+.1f}"
    )

    out = args.out
    if out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "runs" / "eval" / f"delta_sweep_{ts}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt),
        "opponent": args.opponent,
        "games": args.games,
        "results": rows,
        "best_delta": best["delta"],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Zapisano -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
