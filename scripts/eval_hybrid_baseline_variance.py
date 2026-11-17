"""F0: wielokrotny confirm exec_split_33 + proof — mediana PktT i diagnostyka."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CFG = "exec_split_33"


def _run(cmd: list[str]) -> int:
    log_path = cmd[-1] if cmd[-1].endswith(".json") else None
    print(f"RUN: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        print(f"Błąd rc={rc}: {' '.join(cmd)}", flush=True)
    return rc


def _load_confirm(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summ = data.get("hybrid_summary", {})
    diag = data.get("hybrid_diagnostics", {})
    return {
        "path": str(path),
        "place": summ.get("place"),
        "points": summ.get("points"),
        "moves_executed": diag.get("moves_executed"),
        "pct_generated": diag.get("pct_generated"),
        "exec_fail_rate": diag.get("exec_fail_rate"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default=CFG)
    p.add_argument("--confirm-runs", type=int, default=3)
    p.add_argument("--confirm-games", type=int, default=50)
    p.add_argument("--proof", action="store_true", default=True)
    p.add_argument("--no-proof", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "hybrid_baseline_variance.json",
    )
    args = p.parse_args()
    do_proof = args.proof and not args.no_proof

    out_dir = ROOT / "runs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    confirm_rows: list[dict] = []
    for i in range(1, args.confirm_runs + 1):
        path = out_dir / f"hybrid_confirm_{args.cfg}_{args.confirm_games}g_run{i}.json"
        rc = _run(
            [
                PY,
                "scripts/eval_hybrid_confirm.py",
                "--cfg",
                args.cfg,
                "--games",
                str(args.confirm_games),
                "--out",
                str(path),
            ]
        )
        if rc != 0:
            return rc
        confirm_rows.append(_load_confirm(path))

    pkt_vals = [r["points"] for r in confirm_rows if r["points"] is not None]
    moves_vals = [r["moves_executed"] for r in confirm_rows if r["moves_executed"] is not None]
    exec_fail_vals = [
        r["exec_fail_rate"] for r in confirm_rows if r["exec_fail_rate"] is not None
    ]

    summary = {
        "confirm_runs": len(confirm_rows),
        "pkt_median": statistics.median(pkt_vals) if pkt_vals else None,
        "pkt_min": min(pkt_vals) if pkt_vals else None,
        "pkt_max": max(pkt_vals) if pkt_vals else None,
        "moves_median": statistics.median(moves_vals) if moves_vals else None,
        "exec_fail_rate_median": statistics.median(exec_fail_vals) if exec_fail_vals else None,
        "runs": confirm_rows,
    }

    proof_payload: dict | None = None
    if do_proof:
        proof_path = out_dir / f"hybrid_proof_{args.cfg}_baseline.json"
        rc = _run(
            [
                PY,
                "scripts/eval_hybrid_proof.py",
                "--cfg",
                args.cfg,
                "--out",
                str(proof_path),
            ]
        )
        if rc != 0:
            return rc
        proof_payload = json.loads(proof_path.read_text(encoding="utf-8"))

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "hybrid_baseline_variance_v1",
        "cfg": args.cfg,
        "summary": summary,
        "proof": proof_payload,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Baseline variance: PktT median={summary['pkt_median']} "
        f"range=[{summary['pkt_min']}, {summary['pkt_max']}] "
        f"moves_median={summary['moves_median']}",
        flush=True,
    )
    print(f"Zapisano -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
