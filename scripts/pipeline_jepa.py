"""Pipeline: nagranie danych JEPA → trening → wykres loss."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record-drefsante", type=int, default=20, help="Mecze scripted vs drefsante")
    p.add_argument("--record-scripted", type=int, default=0, help="Dodatkowe mecze scripted vs scripted")
    p.add_argument("--skip-record", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-plot", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max-shards", type=int, default=40)
    p.add_argument("--max-samples", type=int, default=12000)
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
            safe = line.encode(enc, errors="replace").decode(enc, errors="replace")
            print(safe, end="", flush=True)
        return proc.wait()


def main() -> int:
    args = parse_args()
    log_dir = ROOT / "runs" / "jepa"
    log_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_record:
        if args.record_scripted > 0:
            rc = run(
                [
                    PY,
                    "scripts/record_jepa_data.py",
                    "scripted",
                    "scripted",
                    "--games",
                    str(args.record_scripted),
                ],
                log_path=log_dir / "pipeline_record_scripted.log",
            )
            if rc != 0:
                return rc
        if args.record_drefsante > 0:
            rc = run(
                [
                    PY,
                    "scripts/record_jepa_data.py",
                    "scripted",
                    "drefsante",
                    "--games",
                    str(args.record_drefsante),
                ],
                log_path=log_dir / "pipeline_record_drefsante.log",
            )
            if rc != 0:
                print(f"Uwaga: nagranie drefsante zakończone kodem {rc} (częściowe shardy zachowane)")
                if rc != 0 and args.record_scripted <= 0:
                    return rc

    if not args.skip_train:
        rc = run(
            [
                PY,
                "scripts/train_jepa.py",
                "--data",
                "data/jepa/transitions",
                "--exclude-random",
                "--prefer-substr",
                "drefsante",
                "--max-shards",
                str(args.max_shards),
                "--max-samples",
                str(args.max_samples),
                "--epochs",
                str(args.epochs),
            ],
            log_path=log_dir / "pipeline_train.log",
        )
        if rc != 0:
            return rc

    if not args.skip_plot:
        rc = run([PY, "scripts/plot_jepa.py"], log_path=log_dir / "pipeline_plot.log")
        if rc != 0:
            return rc

    print("Pipeline zakończony.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
