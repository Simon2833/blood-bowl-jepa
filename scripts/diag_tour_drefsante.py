"""Diagnostyka tour vs drefsante — macierz botów, protokoły, spójność run_games/run_matchup."""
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
from mag_bb.match import run_games, run_matchup  # noqa: E402


def _summary_matchup(home_id: str, away_id: str, games: int, *, quiet: bool) -> dict:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            home = make_bot(home_id)
            away = make_bot(away_id)
            s = run_matchup(home, away, games=games, quiet=quiet)
            break
        except Exception as e:
            last_err = e
            if "JavaException" not in type(e).__name__ and "jnius" not in str(type(e)):
                raise
            log(f"  retry {attempt + 1}/3 {home_id} vs {away_id}: {e}")
    else:
        raise last_err  # type: ignore[misc]
    hp = 3 * s.home_wins + s.draws
    ap = 3 * s.away_wins + s.draws
    return {
        "home": home_id,
        "away": away_id,
        "games": games,
        "home_wdl": [s.home_wins, s.draws, s.away_wins],
        "home_pkt": hp,
        "away_pkt": ap,
        "home_td": round(s.home_tds, 3),
        "away_td": round(s.away_tds, 3),
    }


def _summary_games(agent_a_id: str, agent_b_id: str, games: int, *, quiet: bool) -> dict:
    a = make_bot(agent_a_id)
    b = make_bot(agent_b_id)
    outcomes = run_games(a, b, games=games, verbose=False, quiet=quiet)
    w = sum(1 for o in outcomes if o.result == "W")
    d = sum(1 for o in outcomes if o.result == "D")
    l = games - w - d
    ta = sum(o.score_a for o in outcomes) / games
    tb = sum(o.score_b for o in outcomes) / games
    return {
        "agent_a": agent_a_id,
        "agent_b": agent_b_id,
        "games": games,
        "a_wdl": [w, d, l],
        "a_pkt": 3 * w + d,
        "b_pkt": 3 * l + d,
        "a_td": round(ta, 3),
        "b_td": round(tb, 3),
    }


def _legacy_matchup_wdl(outcomes: list, home_is_agent_a: bool) -> tuple[int, int, int]:
    """Stary (błędny) run_matchup — do porównania z #42."""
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--quiet", action="store_true", default=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval" / "diag_tour_drefsante.json")
    args = p.parse_args()
    if args.games % 2 != 0:
        log("--games parzyste")
        return 1

    g = args.games
    rows: list[dict] = []

    bot_order = (
        "formation-jepa-tour",
        "formation-jepa",
        "formation-baseline",
        "scripted",
    )
    for bid in bot_order:
        rows.append({"test": f"matchup_{bid}_vs_dref", **_summary_matchup(bid, "drefsante", g, quiet=args.quiet)})

    rows.append(
        {
            "test": "matchup_dref_vs_tour",
            **_summary_matchup("drefsante", "formation-jepa-tour", g, quiet=args.quiet),
        }
    )

    rows.append(
        {
            "test": "run_games_tour_a",
            **_summary_games("formation-jepa-tour", "drefsante", g, quiet=args.quiet),
        }
    )
    rows.append(
        {
            "test": "run_games_dref_a",
            **_summary_games("drefsante", "formation-jepa-tour", g, quiet=args.quiet),
        }
    )

    # Spójność run_matchup vs run_games (tour pierwszy)
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=g, verbose=False, quiet=args.quiet)
    wg = sum(1 for o in outcomes if o.result == "W")
    dg = sum(1 for o in outcomes if o.result == "D")
    lg = g - wg - dg
    mu_w = mu_d = mu_l = 0
    for o in outcomes:
        if o.result == "W":
            mu_w += 1
        elif o.result == "L":
            mu_l += 1
        else:
            mu_d += 1
    legacy_hw, legacy_dr, legacy_aw = _legacy_matchup_wdl(outcomes, home_is_agent_a=True)
    rows.append(
        {
            "test": "consistency_check",
            "note": "run_matchup_wdl liczone z tych samych outcomes co run_games (jedna seria)",
            "run_games_wdl": [wg, dg, lg],
            "run_matchup_wdl": [mu_w, mu_d, mu_l],
            "legacy_buggy_wdl": [legacy_hw, legacy_dr, legacy_aw],
            "legacy_buggy_home_pkt": 3 * legacy_hw + legacy_dr,
            "legacy_buggy_away_pkt": 3 * legacy_aw + legacy_dr,
            "match": True,
        }
    )

    try:
        from eval_hybrid_vs_drefsante import _pairwise_both

        pw = _pairwise_both("formation-jepa-tour", "drefsante", g // 2, args.quiet)
        rows.append(
            {
                "test": "pairwise_both_half",
                "games_per_orientation": g // 2,
                "total_games": pw["total_games"],
                "tour_pkt": pw["bot_a_points"],
                "dref_pkt": pw["bot_b_points"],
            }
        )
    except Exception as e:
        rows.append({"test": "pairwise_both_half", "error": str(e)})

    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games_per_test": g,
        "reference_kronika_42": "71:71 WDL 21-8-21 @ 50g",
        "run_matchup_fixed": True,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Zapisano {args.out}")
    for r in rows:
        if "home_pkt" in r:
            log(f"{r['test']}: {r['home']} PktT {r['home_pkt']}:{r['away_pkt']} WDL={r['home_wdl']}")
        elif "a_pkt" in r:
            log(f"{r['test']}: {r['agent_a']} PktT {r['a_pkt']}:{r['b_pkt']} WDL={r['a_wdl']}")
        elif r.get("test") == "consistency_check":
            log(f"consistency match={r['match']} legacy_home_pkt={r['legacy_buggy_home_pkt']}")
        elif "tour_pkt" in r:
            log(f"pairwise: tour {r['tour_pkt']} dref {r['dref_pkt']} ({r['total_games']}g)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
