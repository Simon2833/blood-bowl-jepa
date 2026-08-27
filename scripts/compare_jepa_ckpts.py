"""Porównaj checkpointy JEPA na tych samych meczach (te same pary, ta sama liczba gier)."""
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
from mag_bb.match import run_matchup  # noqa: E402

DEFAULT_CKPTS = {
    "v1": ROOT / "runs/jepa/v1/baseline_jepa/best.pt",
    "v2": ROOT / "runs/jepa/v2/BEST_CHECKPOINT",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--delta", type=float, default=0.020)
    p.add_argument(
        "--checkpoint",
        action="append",
        nargs=2,
        metavar=("LABEL", "PATH"),
        help="Para etykieta ścieżka (domyślnie v1 + v2)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs/eval" / "ckpt_compare_side_by_side.json",
    )
    return p.parse_args()


def _row(label: str, ckpt: Path, opponent, games: int, *, opp_id: str, delta: float) -> dict:
    FormationJepaBot.register_bot(ckpt, delta_override=delta)
    jepa = FormationJepaBot()
    s = run_matchup(jepa, opponent, games=games)
    pts = s.home_wins * 3 + s.draws
    opp_pts = s.away_wins * 3 + s.draws
    return {
        "label": label,
        "checkpoint": str(ckpt).replace("\\", "/"),
        "opponent": opp_id,
        "games": games,
        "delta": delta,
        "wins": s.home_wins,
        "draws": s.draws,
        "losses": s.away_wins,
        "points": pts,
        "opp_points": opp_pts,
        "td_for": round(s.home_tds, 2),
        "td_against": round(s.away_tds, 2),
    }


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        print("--games musi być parzyste")
        return 1

    pairs = args.checkpoint or [[k, str(v)] for k, v in DEFAULT_CKPTS.items()]
    ckpts: list[tuple[str, Path]] = []
    for label, raw in pairs:
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        if label == "v2" and p.is_file() and p.suffix != ".pt":
            pin = p.read_text(encoding="utf-8").strip()
            p = ROOT / pin if not Path(pin).is_absolute() else Path(pin)
        if not p.is_file():
            print(f"Brak checkpointu {label}: {p}")
            return 1
        ckpts.append((label, p))

    load_scripted()
    load_formation_baseline()
    scripted = make_bot("scripted")
    baseline = make_bot("formation-baseline")

    rows: list[dict] = []
    for label, ckpt in ckpts:
        print(f"\n=== {label} ({ckpt.parent.name}) delta={args.delta} ===")
        for opp, opp_id in ((baseline, "formation-baseline"), (scripted, "scripted")):
            r = _row(label, ckpt, opp, args.games, opp_id=opp_id, delta=args.delta)
            rows.append(r)
            wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
            print(f"  vs {opp_id:<22} {wdl:>9}  pkt {r['points']}:{r['opp_points']}")

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "games": args.games,
        "delta": args.delta,
        "checkpoints": {label: str(p).replace("\\", "/") for label, p in ckpts},
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano -> {args.out}")

    print(f"\n{'label':<6} {'vs scripted':>14} {'vs baseline':>14}")
    print("-" * 38)
    for label, _ in ckpts:
        vs_s = next(r for r in rows if r["label"] == label and r["opponent"] == "scripted")
        vs_b = next(r for r in rows if r["label"] == label and r["opponent"] == "formation-baseline")
        print(
            f"{label:<6} {vs_s['points']:>3}:{vs_s['opp_points']:<9} "
            f"{vs_b['points']:>3}:{vs_b['opp_points']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
