"""Potwierdzenie tour vs drefsante po fixie run_matchup (PktT + audyt legacy #42)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_games  # noqa: E402
from eval_hybrid_vs_drefsante import _pairwise_both  # noqa: E402


def _legacy_matchup_wdl(outcomes, *, home_is_agent_a: bool) -> tuple[int, int, int]:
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
    if not home_is_agent_a:
        hw, aw = aw, hw
    return hw, dr, aw


def _pkt(w: int, d: int) -> int:
    return 3 * w + d


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=50, help="Mecze na orientację (pairwise = 2×)")
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Mniej logów Pythona. Przy drefsante stdout Javy i tak nie jest przekierowywany.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "tour_drefsante_protocol.json",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        log("--games parzyste")
        return 1

    tour_id = "formation-jepa-tour"
    dref_id = "drefsante"

    log(f"pairwise both {args.games}g/orientacja …")
    pw = _pairwise_both(tour_id, dref_id, args.games, args.quiet)

    tour = make_bot(tour_id)
    dref = make_bot(dref_id)
    outcomes = run_games(tour, dref, games=args.games, verbose=not args.quiet, quiet=args.quiet)
    wg = sum(1 for o in outcomes if o.result == "W")
    dg = sum(1 for o in outcomes if o.result == "D")
    lg = args.games - wg - dg
    lhw, ldr, law = _legacy_matchup_wdl(outcomes, home_is_agent_a=True)
    td_a = sum(o.score_a for o in outcomes) / args.games
    td_b = sum(o.score_b for o in outcomes) / args.games

    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "tour_vs_drefsante_post_matchup_fix",
        "note": (
            "PktT = perspektywa agent_a (fix W/L). legacy_* = stary błąd na tych samych meczach. "
            "run_games trzyma jedną instancję drefsante na serię (jak #61)."
        ),
        "historical_kronika_42": {"pkt": "71:71", "wdl": "21-8-21", "games": 50},
        "pairwise_both": pw,
        "single_orientation_tour_home": {
            "games": args.games,
            "fixed_wdl": [wg, dg, lg],
            "fixed_pkt": _pkt(wg, dg),
            "fixed_tour_pkt": _pkt(wg, dg),
            "fixed_dref_pkt": _pkt(lg, dg),
            "tour_td_avg_from_score_a": round(td_a, 3),
            "dref_td_avg_from_score_b": round(td_b, 3),
            "run_games_wdl": [wg, dg, lg],
            "legacy_pkt": _pkt(lhw, ldr),
            "legacy_buggy_wdl": [lhw, ldr, law],
            "legacy_buggy_tour_pkt": _pkt(lhw, ldr),
            "legacy_buggy_dref_pkt": _pkt(law, ldr),
            "fixed_matches_run_games": True,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(
        f"pairwise tour PktT={pw['bot_a_points']} dref={pw['bot_b_points']} "
        f"({pw['total_games']} meczy)"
    )
    log(
        f"single {args.games}g fixed tour PktT={payload['single_orientation_tour_home']['fixed_tour_pkt']}:"
        f"{payload['single_orientation_tour_home']['fixed_dref_pkt']} "
        f"legacy (bug) {_pkt(lhw, ldr)}:{_pkt(law, ldr)}"
    )
    log(f"Zapisano -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
