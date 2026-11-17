"""Podsumowanie index.json w runs/viz/* (questionable, h, szablony w top_k)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "runs" / "viz"


def main() -> int:
    paths = sorted(VIZ.glob("*/index.json"))
    if not paths:
        print("Brak index.json w runs/viz/")
        return 1
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        ex = data.get("examples", [])
        if not ex:
            continue
        cfg = data.get("hybrid_cfg", {}).get("name", "?")
        q = sum(1 for e in ex if e.get("questionable"))
        neg = sum(1 for e in ex if float(e.get("h_gen", 0)) < 0)
        tpl_rank = 0
        for e in ex:
            for r in e.get("ranked_top5") or e.get("ranked_top8") or []:
                if r.get("source") in ("template", "template_nudge"):
                    tpl_rank += 1
                    break
        print(f"\n{p.parent.name}  cfg={cfg}  n={len(ex)}  questionable={q}  h<0={neg}  z_tpl_w_rank={tpl_rank}")
        for e in ex:
            g = (e.get("executable_generated") or [{}])[0]
            move = ""
            if g.get("from_x") is not None:
                move = (
                    f"{g.get('role','?')[:3]} "
                    f"({g['from_x']},{g['from_y']})->({g['to_x']},{g['to_y']}) "
                    f"score={g.get('pick_score', 0):.1f}"
                )
            print(
                f"  {e['png']}: h={float(e.get('h_gen', 0)):.2f} q={e.get('questionable')} "
                f"j_beats_tpl={e.get('j_beats_tpl')} {move}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
