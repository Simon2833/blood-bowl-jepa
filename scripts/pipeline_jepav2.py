"""Pipeline JEPA v2: freeze v1 → nagranie (balanced) → trening → pin v2 → opcjonalna ewaluacja.

v1 (zamrożone, nie nadpisywane):
  - formation-jepa      → runs/jepa/v1/baseline_jepa/   (CHECKPOINT_SCRIPTED)
  - formation-jepa-dref → runs/jepa/v1/dref_jepa/       (BEST_CHECKPOINT)

v2 (ten pipeline):
  - trening → runs/jepa/v2/<timestamp>/best.pt
  - pin     → runs/jepa/v2/BEST_CHECKPOINT
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
V2_DIR = ROOT / "runs" / "jepa" / "v2"
V2_PIN = V2_DIR / "BEST_CHECKPOINT"
BALANCE_GROUPS = "scripted_vs_scripted,drefsante"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games-scripted", type=int, default=30, help="Mecze scripted vs scripted")
    p.add_argument(
        "--games-drefsante",
        type=int,
        default=None,
        help="Mecze scripted vs drefsante (domyślnie = games-scripted)",
    )
    p.add_argument("--skip-freeze", action="store_true", help="Pomiń freeze v1 (jeśli już jest)")
    p.add_argument("--skip-record", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-stats", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-plot", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max-shards", type=int, default=40, help="Łącznie; po równo z każdej grupy")
    p.add_argument("--max-samples", type=int, default=12000)
    p.add_argument("--max-val-samples", type=int, default=2000)
    p.add_argument("--eval-games", type=int, default=12, help="Mecze vs scripted (v2 ckpt)")
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Wznów trening v2 z best.pt (nie dotyka v1)",
    )
    p.add_argument("--force-freeze", action="store_true", help="Nadpisz v1 przy freeze")
    return p.parse_args()


def run(cmd: list[str], *, log_path: Path | None = None) -> int:
    print("+", " ".join(cmd), flush=True)
    if log_path is None:
        return subprocess.call(cmd, cwd=ROOT)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            f.write(line)
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"), end="", flush=True)
        return proc.wait()


def main() -> int:
    args = parse_args()
    games_dref = args.games_drefsante if args.games_drefsante is not None else args.games_scripted
    log_dir = V2_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = log_dir / "pipeline_manifest.json"

    if not args.skip_freeze:
        freeze_cmd = [PY, "scripts/freeze_jepa_v1.py"]
        if args.force_freeze:
            freeze_cmd.append("--force")
        rc = run(freeze_cmd, log_path=log_dir / "freeze_v1.log")
        if rc != 0:
            return rc

    if not args.skip_record:
        if args.games_scripted > 0:
            rc = run(
                [
                    PY,
                    "scripts/record_jepa_data.py",
                    "scripted",
                    "scripted",
                    "--games",
                    str(args.games_scripted),
                ],
                log_path=log_dir / "record_scripted.log",
            )
            if rc != 0:
                return rc
        if games_dref > 0:
            rc = run(
                [
                    PY,
                    "scripts/record_jepa_data.py",
                    "scripted",
                    "drefsante",
                    "--games",
                    str(games_dref),
                ],
                log_path=log_dir / "record_drefsante.log",
            )
            if rc != 0:
                print(f"Uwaga: nagranie drefsante kod={rc} (częściowe shardy OK)")

    if not args.skip_stats:
        run([PY, "scripts/stats_jepa_data.py"], log_path=log_dir / "stats.log")

    if not args.skip_train:
        train_cmd = [
            PY,
            "scripts/train_jepa.py",
            "--data",
            "data/jepa/transitions",
            "--out",
            str(V2_DIR),
            "--exclude-random",
            "--balance-substrs",
            BALANCE_GROUPS,
            "--max-shards",
            str(args.max_shards),
            "--max-samples",
            str(args.max_samples),
            "--max-val-samples",
            str(args.max_val_samples),
            "--epochs",
            str(args.epochs),
            "--pin",
            str(V2_PIN),
        ]
        if args.resume is not None:
            train_cmd.extend(["--resume", str(args.resume)])
        rc = run(train_cmd, log_path=log_dir / "train_v2.log")
        if rc != 0:
            return rc

    if not args.skip_plot:
        histories = sorted(V2_DIR.glob("*/history.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        plot_cmd = [PY, "scripts/plot_jepa.py"]
        if histories:
            plot_cmd.extend(["--history", str(histories[0])])
        run(plot_cmd, log_path=log_dir / "plot_v2.log")

    eval_report = None
    if not args.skip_eval and V2_PIN.is_file():
        ckpt = V2_PIN.read_text(encoding="utf-8").strip()
        out_eval = log_dir / f"eval_v2_{args.eval_games}g.json"
        rc = run(
            [
                PY,
                "scripts/eval_jepa_report.py",
                "--games",
                str(args.eval_games),
                "--skip-drefsante",
                "--checkpoint",
                ckpt,
                "--out",
                str(out_eval),
            ],
            log_path=log_dir / "eval_v2.log",
        )
        if out_eval.is_file():
            eval_report = json.loads(out_eval.read_text(encoding="utf-8"))

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "version": "jepav2",
        "v1_frozen": not args.skip_freeze,
        "record": {
            "scripted_vs_scripted": args.games_scripted if not args.skip_record else 0,
            "scripted_vs_drefsante": games_dref if not args.skip_record else 0,
        },
        "train": {
            "balance_substrs": BALANCE_GROUPS,
            "max_shards": args.max_shards,
            "epochs": args.epochs,
            "out_dir": str(V2_DIR),
            "pin": str(V2_PIN),
            "checkpoint": V2_PIN.read_text(encoding="utf-8").strip() if V2_PIN.is_file() else None,
        },
        "eval_v2_vs_scripted": eval_report,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest v2 -> {manifest_path}")
    print("v1 baseline jepa / dref — bez zmian (runs/jepa/v1/)")
    if V2_PIN.is_file():
        print(f"v2 pin -> {V2_PIN.read_text(encoding='utf-8').strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
