"""Agreguj run1–3 confirm + opcjonalnie proof → hybrid_baseline_variance.json."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_run(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summ = data.get("hybrid_summary", {})
    diag = data.get("hybrid_diagnostics", {})
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "place": summ.get("place"),
        "points": summ.get("points"),
        "sum_tds": summ.get("sum_tds"),
        "moves_executed": diag.get("moves_executed"),
        "pct_generated": diag.get("pct_generated"),
        "exec_fail_rate": diag.get("exec_fail_rate"),
        "pct_gen_beats_tpl": (diag.get("source_margin") or {}).get("pct_gen_beats_tpl"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs",
        nargs="*",
        type=Path,
        default=[
            ROOT / "runs/eval/hybrid_confirm_exec_split_33_50g_run1.json",
            ROOT / "runs/eval/hybrid_confirm_exec_split_33_50g_run2.json",
            ROOT / "runs/eval/hybrid_confirm_exec_split_33_50g_run3.json",
        ],
    )
    p.add_argument("--proof", type=Path, default=ROOT / "runs/eval/hybrid_proof_exec_split_33_baseline.json")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs/eval/hybrid_baseline_variance.json",
    )
    args = p.parse_args()

    rows: list[dict] = []
    for path in args.runs:
        if not path.is_file():
            print(f"Brak: {path}", file=sys.stderr)
            continue
        rows.append(_load_run(path))

    if not rows:
        print("Brak plików confirm.", file=sys.stderr)
        return 1

    pkt = [r["points"] for r in rows if r["points"] is not None]
    moves = [r["moves_executed"] for r in rows if r["moves_executed"] is not None]
    ef = [r["exec_fail_rate"] for r in rows if r["exec_fail_rate"] is not None]

    proof_payload = None
    if args.proof.is_file():
        proof_payload = json.loads(args.proof.read_text(encoding="utf-8"))

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "hybrid_baseline_variance_v1",
        "cfg": "exec_split_33",
        "summary": {
            "confirm_runs": len(rows),
            "pkt_median": statistics.median(pkt) if pkt else None,
            "pkt_min": min(pkt) if pkt else None,
            "pkt_max": max(pkt) if pkt else None,
            "moves_median": statistics.median(moves) if moves else None,
            "exec_fail_rate_median": statistics.median(ef) if ef else None,
            "runs": rows,
        },
        "proof": proof_payload,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"PktT median={payload['summary']['pkt_median']} "
        f"[{payload['summary']['pkt_min']}, {payload['summary']['pkt_max']}] "
        f"n={len(rows)} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
