"""Batch 8g sweeps z planu generated vs templates (F1–F4)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

PHASES: dict[str, tuple[str, ...]] = {
    "f1_ablation": ("tpl_only_force", "exec_split_33", "gen_only_force"),
    "f3a_tpl_bias": ("exec_split_33", "tpl_bias_02", "tpl_bias_05", "tpl_bias_10"),
    "f3b_gate_src": ("gate_tpl_neg10_gen_neg05", "gate_tpl_neg05_gen_neg10"),
    "f3c_nudges": ("tpl_nudges",),
    "f3d_pick_mode": ("exec_split_pick_jepa_max", "exec_split_pick_blend"),
    "f4_exec": ("exec_path_25", "exec_path_50", "exec_fallback", "exec_fallback_moves2"),
}


def _run_phase(name: str, variants: tuple[str, ...], games: int, out: Path) -> int:
    cmd = [
        PY,
        str(ROOT / "scripts" / "tune_hybrid_sweep.py"),
        "--games",
        str(games),
        "--metric",
        "pkt",
        "--quiet",
        "--out",
        str(out),
        "--variants",
        *variants,
    ]
    print(f"=== {name} -> {out} ===", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=8)
    p.add_argument(
        "--phases",
        nargs="*",
        default=list(PHASES.keys()),
        choices=list(PHASES.keys()),
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "eval")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for phase in args.phases:
        out = args.out_dir / f"hybrid_plan_{phase}_{args.games}g.json"
        if _run_phase(phase, PHASES[phase], args.games, out) != 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
