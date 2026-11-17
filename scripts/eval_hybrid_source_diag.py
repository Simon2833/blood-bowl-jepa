"""Diagnostyka margin JEPA: generated vs najlepszy szablon MB (RR + source_margin)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot  # noqa: E402
from mag_bb.bots.registry import register_all  # noqa: E402
from mag_bb.eval.ablation import (  # noqa: E402
    EvalReport,
    build_ranking,
    print_ranking,
    run_round_robin_eval,
)
from mag_bb.jepa.progress import log  # noqa: E402
from tune_hybrid_sweep import PIN_PATH, SCREEN_BOTS, apply_variant  # noqa: E402

HYBRID_BOT = "formation-hybrid-jepa"
DEFAULT_CFG = "exec_split_33"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default=DEFAULT_CFG)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON (domyślnie runs/eval/hybrid_source_diag_<cfg>_<N>g.json)",
    )
    args = p.parse_args()
    if args.games % 2 != 0:
        log("Błąd: --games musi być parzyste")
        return 1

    out = args.out or ROOT / "runs" / "eval" / f"hybrid_source_diag_{args.cfg}_{args.games}g.json"
    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    try:
        cfg = apply_variant(args.cfg)
        register_all()
        FormationHybridJepaBot.reset_source_stats()

        log(f"Hybrid source diag: cfg={args.cfg} | RR {args.games}g | margin JEPA gen vs tpl")
        stats, pairs = run_round_robin_eval(
            games=args.games, bots=SCREEN_BOTS, quiet=args.quiet
        )
        print_ranking(stats)

        diag = FormationHybridJepaBot.get_source_stats()
        margin = diag.get("source_margin", {})
        ranking = build_ranking(stats)
        hybrid = next((r for r in ranking if r["bot_id"] == HYBRID_BOT), None)
        place = next(
            (i for i, r in enumerate(ranking, 1) if r["bot_id"] == HYBRID_BOT),
            None,
        )

        log(
            f"Hybrid: place={place} PktT={hybrid['points'] if hybrid else '?'} "
            f"pct_gen_beats_tpl={margin.get('pct_gen_beats_tpl', '?')}% "
            f"avg_margin={margin.get('avg_margin_gen_minus_tpl', '?')} "
            f"pct_chosen_gen={margin.get('pct_chosen_generated', '?')}%"
        )

        report = EvalReport(
            created_at=datetime.now().isoformat(timespec="seconds"),
            games_per_pair=args.games,
            bots=list(SCREEN_BOTS),
            pairs=pairs,
            ranking=ranking,
        )
        payload = report.to_dict()
        payload["protocol"] = "hybrid_source_diag_v1"
        payload["hybrid_cfg"] = cfg
        payload["hybrid_summary"] = {
            "place": place,
            "points": hybrid["points"] if hybrid else None,
        }
        payload["hybrid_diagnostics"] = diag
        payload["source_margin"] = margin
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"Zapisano -> {out}")
        return 0
    finally:
        if pin_backup is not None:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
