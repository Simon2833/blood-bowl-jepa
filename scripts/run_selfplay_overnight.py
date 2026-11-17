"""Nocny pakiet: self-play (g13+) + checki vs v1 + opcjonalny RR na końcu."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAMP = ROOT / "runs" / "jepa" / "selfplay" / "g12" / "train" / "20261029_230700" / "best.pt"
DEFAULT_PREV = ROOT / "runs" / "jepa" / "selfplay" / "g08" / "train" / "20261029_224355" / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=20)
    p.add_argument("--first-generation-index", type=int, default=13)
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--init-ckpt", type=Path, default=DEFAULT_CHAMP)
    p.add_argument("--prev-ckpt", type=Path, default=DEFAULT_PREV)
    p.add_argument("--vs-v1-every", type=int, default=6)
    p.add_argument("--vs-v1-games", type=int, default=100)
    p.add_argument("--rr-games", type=int, default=20)
    p.add_argument("--rr-min-margin", type=int, default=6)
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "runs" / "jepa" / "selfplay" / "overnight_manifest.json",
    )
    return p.parse_args()


def _run(cmd: list[str]) -> int:
    print(">> " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    args = parse_args()
    py = sys.executable
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = {
        "started_at": started,
        "plan": "balans_noc",
        "generations": args.generations,
        "first_generation_index": args.first_generation_index,
        "games": args.games,
        "vs_v1_every": args.vs_v1_every,
        "vs_v1_games": args.vs_v1_games,
        "rr_games": args.rr_games,
        "rr_min_margin": args.rr_min_margin,
        "init_ckpt": str(args.init_ckpt).replace("\\", "/"),
        "prev_ckpt": str(args.prev_ckpt).replace("\\", "/"),
        "pin_scripted_untouched": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest: {args.manifest}", flush=True)

    rc = _run(
        [
            py,
            str(ROOT / "scripts" / "selfplay_jepa_generations.py"),
            "--generations",
            str(args.generations),
            "--first-generation-index",
            str(args.first_generation_index),
            "--games",
            str(args.games),
            "--epochs",
            str(args.epochs),
            "--init-ckpt",
            str(args.init_ckpt),
            "--prev-ckpt",
            str(args.prev_ckpt),
            "--seed-max-shards",
            "0",
            "--vs-v1-every",
            str(args.vs_v1_every),
            "--vs-v1-games",
            str(args.vs_v1_games),
        ]
    )
    manifest["selfplay_exit"] = rc
    if rc != 0:
        manifest["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return rc

    rc2 = _run(
        [
            py,
            str(ROOT / "scripts" / "selfplay_checkpoint_eval.py"),
            "--games",
            str(args.vs_v1_games),
            "--rr-games",
            str(args.rr_games),
            "--rr-min-margin",
            str(args.rr_min_margin),
        ]
    )
    manifest["checkpoint_exit"] = rc2
    manifest["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rc2 if rc2 != 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
