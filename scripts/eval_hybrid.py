"""Screening turnieju z formation-hybrid-jepa — porównanie vs tour i jepa."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import (  # noqa: E402
    EvalReport,
    build_ranking,
    print_ranking,
    run_round_robin_eval,
)
from mag_bb.jepa.progress import log  # noqa: E402

HYBRID_BOT = "formation-hybrid-jepa"
HYBRID_BOTS = (
    "scripted",
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-tour",
    HYBRID_BOT,
)


def _collect_hybrid_diagnostics() -> dict | None:
    try:
        from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot

        return FormationHybridJepaBot.get_source_stats()
    except Exception:
        return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8, help="Mecze na parę (parzyste)")
    p.add_argument("--bots", nargs="*", default=None, help=f"Domyślnie: {', '.join(HYBRID_BOTS)}")
    p.add_argument("--out", type=Path, default=None, help="JSON wyjściowy")
    p.add_argument("--quiet", action="store_true", help="Wycisz mecze")
    p.add_argument("--with-drefsante", action="store_true", help="Dodaj drefsante do turnieju")
    args = p.parse_args()

    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    bots = list(HYBRID_BOTS)
    if args.bots:
        bots = list(dict.fromkeys(args.bots))
    if args.with_drefsante and "drefsante" not in bots:
        bots.append("drefsante")

    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "runs" / "eval" / f"hybrid_screen_{stamp}.json"

    log(f"Hybrid screening: {', '.join(bots)} | {args.games} meczy/para")
    register_all()
    try:
        from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot

        FormationHybridJepaBot.reset_source_stats()
    except Exception:
        pass
    stats, pairs = run_round_robin_eval(games=args.games, bots=tuple(bots), quiet=args.quiet)
    print_ranking(stats)

    hybrid_diag = _collect_hybrid_diagnostics()
    if hybrid_diag:
        log(
            f"Hybrid picks: template={hybrid_diag.get('template', 0)} "
            f"nudge={hybrid_diag.get('template_nudge', 0)} "
            f"generated={hybrid_diag.get('generated', 0)} "
            f"gate_skips={hybrid_diag.get('gate_skips', 0)} "
            f"moves={hybrid_diag.get('moves_executed', 0)}"
        )

    report = EvalReport(
        created_at=datetime.now().isoformat(timespec="seconds"),
        games_per_pair=args.games,
        bots=bots,
        pairs=pairs,
        ranking=build_ranking(stats),
    )
    payload = report.to_dict()
    payload["note"] = "Hybrid formations screening: templates + generated candidates"
    if hybrid_diag:
        payload["hybrid_diagnostics"] = hybrid_diag
    pin = ROOT / "runs" / "eval" / "hybrid_config.json"
    if pin.is_file():
        payload["hybrid_config"] = pin.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Zapisano -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
