"""H2H tour (wariant JEPA ckpt) vs drefsante — parzyste gry, alternacja (run_matchup po fixie W/L).

Uwaga: Kronika #42 (71:71) była liczona starym błędnym run_matchup; porównanie → eval_tour_drefsante_protocol.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import register_tour_variant  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402

DEFAULT_CASES = (
    ("g01", ROOT / "runs/jepa/selfplay/g01/train/20261029_214326/best.pt"),
    ("g30", ROOT / "runs/jepa/selfplay/g30/train/20261030_031111/best.pt"),
    ("v1", None),
)


def _pkt(w: int, d: int) -> int:
    return 3 * w + d


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case",
        action="append",
        help="label:ścieżka_ckpt (label=v1 → pin CHECKPOINT_SCRIPTED)",
    )
    p.add_argument("--games", type=int, default=50, help="Mecze (parzyste; confirm #42=50)")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON (domyślnie runs/eval/tour_ckpt_vs_drefsante_<stamp>.json)",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Wycisz logi meczów (zalecane przy drefsante / długich seriach)",
    )
    p.add_argument(
        "--pairwise",
        action="store_true",
        help="Dwie orientacje (jak #79): suma PktT z tour-as-home i tour-as-away",
    )
    return p.parse_args()


def _parse_cases(raw: list[str] | None) -> list[tuple[str, Path | None]]:
    if not raw:
        return list(DEFAULT_CASES)
    out: list[tuple[str, Path | None]] = []
    for item in raw:
        if ":" not in item:
            raise SystemExit(f"Zły --case {item!r}; oczekiwano label:ckpt")
        label, path_s = item.split(":", 1)
        label = label.strip()
        path_s = path_s.strip()
        if label.lower() == "v1" or path_s.lower() in ("v1", "scripted", "pin"):
            out.append((label, None))
        else:
            out.append((label, Path(path_s)))
    return out


def _eval_one(label: str, ckpt: Path | None, games: int, *, quiet: bool) -> dict:
    if ckpt is None:
        tour = make_bot("formation-jepa-tour")
        ckpt_resolved = resolve_jepa_checkpoint(pin="scripted")
    else:
        ckpt_resolved = resolve_jepa_checkpoint(ckpt)
        bot_id = f"jepa-tour-drefcmp-{label}"
        cls = register_tour_variant(bot_id, ckpt_resolved)
        tour = cls()
    dref = make_bot("drefsante")
    log(f"=== {label}: {tour.name} vs drefsante ({games}g) ckpt={ckpt_resolved} ===")
    from mag_bb.match import run_games

    outcomes = run_games(tour, dref, games=games, verbose=not quiet, quiet=quiet)
    w = sum(1 for o in outcomes if o.result == "W")
    d = sum(1 for o in outcomes if o.result == "D")
    l = games - w - d
    tour_pkt = _pkt(w, d)
    dref_pkt = _pkt(l, d)
    td_tour = sum(o.score_a for o in outcomes) / games
    td_dref = sum(o.score_b for o in outcomes) / games
    return {
        "label": label,
        "ckpt": str(ckpt_resolved).replace("\\", "/"),
        "games": games,
        "tour_wdl": [w, d, l],
        "tour_pkt": tour_pkt,
        "dref_pkt": dref_pkt,
        "fixed_pkt": tour_pkt,
        "td_avg_tour": round(td_tour, 3),
        "td_avg_dref": round(td_dref, 3),
        "tour_td_avg_from_score_a": round(td_tour, 3),
        "engine": "run_games(agent_a=tour)",
    }


def _tour_agent(label: str, ckpt: Path | None):
    if ckpt is None:
        tour = make_bot("formation-jepa-tour")
        ckpt_resolved = resolve_jepa_checkpoint(pin="scripted")
        return tour, ckpt_resolved, "formation-jepa-tour"
    ckpt_resolved = resolve_jepa_checkpoint(ckpt)
    bot_id = f"jepa-tour-drefcmp-{label}"
    cls = register_tour_variant(bot_id, ckpt_resolved)
    return cls(), ckpt_resolved, bot_id


def _eval_pairwise(label: str, ckpt: Path | None, games: int, *, quiet: bool) -> dict:
    tour, ckpt_resolved, bot_id = _tour_agent(label, ckpt)
    from mag_bb.match import run_games

    dref = make_bot("drefsante")
    log(f"=== {label} home: {games}g ckpt={ckpt_resolved} ===")
    home = run_games(tour, dref, games=games, verbose=not quiet, quiet=quiet)
    tour, _, _ = _tour_agent(label, ckpt)
    dref = make_bot("drefsante")
    log(f"=== {label} away: {games}g ===")
    away = run_games(dref, tour, games=games, verbose=not quiet, quiet=quiet)

    def _split(outcomes, *, tour_is_a: bool) -> tuple[int, int, int, float, float]:
        w = d = l = 0
        td_t = td_d = 0
        for o in outcomes:
            if tour_is_a:
                td_t += o.score_a
                td_d += o.score_b
                if o.result == "W":
                    w += 1
                elif o.result == "L":
                    l += 1
                else:
                    d += 1
            else:
                td_t += o.score_b
                td_d += o.score_a
                if o.result == "L":
                    w += 1
                elif o.result == "W":
                    l += 1
                else:
                    d += 1
        n = len(outcomes)
        return w, d, l, td_t / n, td_d / n

    hw, hd, hl, htd_t, htd_d = _split(home, tour_is_a=True)
    aw, ad, al, atd_t, atd_d = _split(away, tour_is_a=False)
    tour_pkt = _pkt(hw, hd) + _pkt(aw, ad)
    dref_pkt = _pkt(hl, hd) + _pkt(al, ad)
    return {
        "label": label,
        "bot_id": bot_id,
        "ckpt": str(ckpt_resolved).replace("\\", "/"),
        "games_per_orientation": games,
        "total_games": 2 * games,
        "tour_pkt": tour_pkt,
        "dref_pkt": dref_pkt,
        "fixed_pkt": tour_pkt,
        "tour_td_avg_from_score": round((htd_t + atd_t) / 2, 3),
        "dref_td_avg_from_score": round((htd_d + atd_d) / 2, 3),
        "as_home": {
            "tour_wdl": [hw, hd, hl],
            "tour_pkt": _pkt(hw, hd),
            "dref_pkt": _pkt(hl, hd),
            "tour_td_avg_from_score_a": round(htd_t, 3),
            "dref_td_avg_from_score_b": round(htd_d, 3),
        },
        "as_away": {
            "tour_wdl": [aw, ad, al],
            "tour_pkt": _pkt(aw, ad),
            "dref_pkt": _pkt(al, ad),
            "tour_td_avg_from_score": round(atd_t, 3),
            "dref_td_avg_from_score": round(atd_d, 3),
        },
        "engine": "run_games both orientations, one drefsante instance",
    }


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0 or args.games <= 0:
        log("Błąd: --games parzyste i > 0")
        return 1
    cases = _parse_cases(args.case)
    rows = []
    for label, ckpt in cases:
        if args.pairwise:
            rows.append(_eval_pairwise(label, ckpt, args.games, quiet=args.quiet))
        else:
            rows.append(_eval_one(label, ckpt, args.games, quiet=args.quiet))
        r = rows[-1]
        if "tour_wdl" in r:
            log(
                f"{label}: PktT {r['tour_pkt']}:{r['dref_pkt']} "
                f"WDL={r['tour_wdl']} TD~{r['td_avg_tour']}:{r['td_avg_dref']}"
            )
        else:
            log(
                f"{label}: PktT {r['tour_pkt']}:{r['dref_pkt']} "
                f"TD~{r['tour_td_avg_from_score']}:{r['dref_td_avg_from_score']}"
            )

    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "tour_ckpt_vs_drefsante_pairwise" if args.pairwise else "tour_ckpt_vs_drefsante",
        "games": args.games,
        "perspective": "tour = agent_a w run_games (PktT tour)",
        "reference_kronika": "#42 tour vs dref 50g 71:71",
        "cases": rows,
    }
    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "runs" / "eval" / f"tour_ckpt_vs_drefsante_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Zapisano {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
