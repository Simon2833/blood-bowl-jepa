"""A/B test hybrid: conservative vs full hybrid vs template-only (+ tour ref)."""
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

AB_BOTS = (
    "scripted",
    "drefsante",
    "formation-conservative",
    "formation-hybrid-jepa",
    "formation-hybrid-template-jepa",
    "formation-jepa-tour",
)


def _hybrid_diagnostics() -> dict:
    out: dict = {}
    try:
        from mag_bb.agents.formation_hybrid_jepa import (
            FormationHybridJepaBot,
            FormationHybridTemplateJepaBot,
        )

        out["formation-hybrid-jepa"] = FormationHybridJepaBot.get_source_stats()
        out["formation-hybrid-template-jepa"] = FormationHybridTemplateJepaBot.get_source_stats()
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _reset_hybrid_stats() -> None:
    try:
        from mag_bb.agents.formation_hybrid_jepa import (
            FormationHybridJepaBot,
            FormationHybridTemplateJepaBot,
        )

        FormationHybridJepaBot.reset_source_stats()
        FormationHybridTemplateJepaBot.reset_source_stats()
    except Exception:
        pass


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8, help="Mecze na parę (parzyste)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    out = args.out or ROOT / "runs" / "eval" / f"hybrid_ab_{args.games}g.json"
    log(f"A/B hybrid: {', '.join(AB_BOTS)} | {args.games} meczy/para")
    register_all()
    _reset_hybrid_stats()
    stats, pairs = run_round_robin_eval(games=args.games, bots=AB_BOTS, quiet=args.quiet)
    print_ranking(stats)

    diag = _hybrid_diagnostics()
    for bot_id, d in diag.items():
        if bot_id == "error":
            continue
        log(
            f"{bot_id}: picks={d.get('picks')} moves={d.get('moves_executed')} "
            f"gate_skips={d.get('gate_skips')} tpl={d.get('pct_template')}% gen={d.get('pct_generated')}%"
        )

    payload = EvalReport(
        created_at=datetime.now().isoformat(timespec="seconds"),
        games_per_pair=args.games,
        bots=list(AB_BOTS),
        pairs=pairs,
        ranking=build_ranking(stats),
    ).to_dict()
    payload["note"] = (
        "A/B: conservative=skip residual bez JEPA; hybrid=full pool; "
        "hybrid-template=tylko 6 MB templates"
    )
    payload["hybrid_diagnostics"] = diag
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Zapisano -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
