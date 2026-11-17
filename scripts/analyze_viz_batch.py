"""Szczegółowa analiza jednego folderu runs/viz/* (pod poprawki pickera)."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _first_exec(ex: dict, key: str) -> dict:
    arr = ex.get(key) or []
    return arr[0] if arr else {}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="np. runs/viz/hybrid_dref_audit_24")
    args = p.parse_args()
    idx = args.folder if args.folder.is_absolute() else ROOT / args.folder
    data = json.loads((idx / "index.json").read_text(encoding="utf-8"))
    ex = data.get("examples", [])
    if not ex:
        print("Brak examples")
        return 1

    cfg = data.get("hybrid_cfg", {}).get("name", "?")
    q = [e for e in ex if e.get("questionable")]
    neg_h = [e for e in ex if float(e.get("h_gen", 0)) < 0]
    low_score = []
    no_tpl_rank = []
    roles_q = Counter()
    for e in ex:
        g = _first_exec(e, "executable_generated")
        t = _first_exec(e, "executable_template")
        gs = float(g.get("pick_score") or 0)
        ts = float(t.get("pick_score") or 0)
        if gs <= 1.5:
            low_score.append(e)
        ranked = e.get("ranked_top5") or []
        if not any(r.get("source") in ("template", "template_nudge") for r in ranked):
            no_tpl_rank.append(e)
        if e.get("questionable"):
            roles_q[g.get("role") or "?"] += 1

    scores = [
        float(_first_exec(e, "executable_generated").get("pick_score") or 0) for e in ex
    ]
    tpl_gap = []
    for e in ex:
        g = _first_exec(e, "executable_generated")
        t = _first_exec(e, "executable_template")
        tpl_gap.append(float(t.get("pick_score") or 0) - float(g.get("pick_score") or 0))

    print(f"folder={idx.name} cfg={cfg} n={len(ex)}")
    print(f"  questionable={len(q)}/{len(ex)} ({100*len(q)/len(ex):.0f}%)")
    print(f"  h<0={len(neg_h)}  pick_score<=1.5={len(low_score)}  brak tpl w ranked={len(no_tpl_rank)}")
    if scores:
        print(f"  pick_score: min={min(scores):.1f} med={statistics.median(scores):.1f} max={max(scores):.1f}")
    if tpl_gap:
        print(
            f"  tpl_exec - gen_exec: med={statistics.median(tpl_gap):+.1f} "
            f"avg={statistics.mean(tpl_gap):+.1f}"
        )
    if roles_q:
        print(f"  questionable roles: {dict(roles_q)}")

    print("\n--- questionable ---")
    for e in q:
        g = _first_exec(e, "executable_generated")
        t = _first_exec(e, "executable_template")
        print(
            f"  {e['png']}: h={float(e['h_gen']):.2f} "
            f"gen={g.get('role')} score={g.get('pick_score')} "
            f"tpl_score={t.get('pick_score')} j_beats_tpl_topk={e.get('j_beats_tpl_topk')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
