"""Szukaj lepszego JEPA v2: sweep delta + warianty treningu + szybka gra vs scripted.

Nie nadpisuje v1. Aktualizuje runs/jepa/v2/BEST_CHECKPOINT tylko gdy wynik vs scripted
przewyższa dotychczasowy najlepszy v2 (domyślnie próg = 31 pkt jak v1).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.bots.loaders import load_scripted  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402

PY = sys.executable
V2_DIR = ROOT / "runs" / "jepa" / "v2"
V2_PIN = V2_DIR / "BEST_CHECKPOINT"
V1_BASELINE = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"
LOCK = V2_DIR / ".search_jepa_v2.lock"
MANIFEST = V2_DIR / "search_manifest.json"

DELTAS = (0.012, 0.015, 0.018, 0.020, 0.025, 0.030)

TRAIN_CONFIGS: list[dict] = [
    {
        "id": "ft_v1_bal40",
        "desc": "Fine-tune v1 na 40 shardach balanced (lr=1e-4)",
        "args": [
            "--resume", str(V1_BASELINE),
            "--max-shards", "40",
            "--balance-substrs", "scripted_vs_scripted,drefsante",
            "--max-samples", "12000",
            "--max-val-samples", "2000",
            "--epochs", "25",
            "--lr", "1e-4",
            "--patience", "6",
        ],
    },
    {
        "id": "scripted40",
        "desc": "Od zera, tylko scripted_vs_scripted (40 shardów)",
        "args": [
            "--only-substr", "scripted_vs_scripted",
            "--max-shards", "40",
            "--max-samples", "12000",
            "--max-val-samples", "2000",
            "--epochs", "30",
            "--patience", "5",
        ],
    },
    {
        "id": "ft_v1_scripted40",
        "desc": "Fine-tune v1, tylko scripted (40 shardów)",
        "args": [
            "--resume", str(V1_BASELINE),
            "--only-substr", "scripted_vs_scripted",
            "--max-shards", "40",
            "--max-samples", "12000",
            "--max-val-samples", "2000",
            "--epochs", "25",
            "--lr", "1e-4",
            "--patience", "6",
        ],
    },
    {
        "id": "bal60_samples18k",
        "desc": "Balanced 60 shardów, więcej próbek",
        "args": [
            "--max-shards", "60",
            "--balance-substrs", "scripted_vs_scripted,drefsante",
            "--max-samples", "18000",
            "--max-val-samples", "2500",
            "--epochs", "30",
            "--patience", "6",
        ],
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-games", type=int, default=12, help="Mecze vs scripted na wariant")
    p.add_argument("--confirm-games", type=int, default=20, help="Mecze gdy nowy rekord v2")
    p.add_argument("--target-points", type=int, default=31, help="Próg pkt vs scripted (v1)")
    p.add_argument("--only-config", type=str, default=None, help="Id konfiguracji train lub delta_v2")
    p.add_argument("--skip-delta", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--no-pin", action="store_true", help="Nie aktualizuj BEST_CHECKPOINT")
    return p.parse_args()


def _acquire_lock() -> bool:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            old = int(LOCK.read_text(encoding="utf-8").strip())
            os.kill(old, 0)
            print(f"Inny search działa (pid {old}). Zakończ go lub usuń {LOCK}")
            return False
        except (OSError, ValueError):
            LOCK.unlink(missing_ok=True)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    return True


def _release_lock() -> None:
    LOCK.unlink(missing_ok=True)


def _read_pin() -> Path | None:
    if not V2_PIN.is_file():
        return None
    raw = V2_PIN.read_text(encoding="utf-8").strip()
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p if p.is_file() else None


def _eval_scripted(ckpt: Path, games: int, *, delta: float = 0.020) -> dict:
    load_scripted()
    FormationJepaBot.register_bot(ckpt, delta_override=delta)
    jepa = FormationJepaBot()
    scripted = make_bot("scripted")
    s = run_matchup(jepa, scripted, games=games)
    pts = s.home_wins * 3 + s.draws
    opp = s.away_wins * 3 + s.draws
    return {
        "checkpoint": str(ckpt).replace("\\", "/"),
        "delta": delta,
        "games": games,
        "wins": s.home_wins,
        "draws": s.draws,
        "losses": s.away_wins,
        "points": pts,
        "opp_points": opp,
        "td_diff": s.home_tds - s.away_tds,
        "val_loss": _read_val_loss(ckpt),
    }


def _read_val_loss(ckpt: Path) -> float | None:
    try:
        import torch

        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        return float(data.get("best_val", data.get("val_loss", 0)) or 0) or None
    except Exception:
        return None


def _sweep_delta(ckpt: Path, games: int) -> dict:
    rows = []
    for d in DELTAS:
        row = _eval_scripted(ckpt, games, delta=d)
        rows.append(row)
        print(
            f"  delta={d:.3f}  W-D-L={row['wins']}-{row['draws']}-{row['losses']}  "
            f"pkt={row['points']}:{row['opp_points']}"
        )
    best = max(rows, key=lambda r: (r["points"], r["td_diff"]))
    return {"checkpoint": str(ckpt), "games": games, "results": rows, "best": best}


def _run_train(cfg: dict) -> Path | None:
    cmd = [
        PY,
        "scripts/train_jepa.py",
        "--data",
        "data/jepa/transitions",
        "--out",
        str(V2_DIR),
        "--exclude-random",
    ] + cfg["args"]
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        print(f"Trening {cfg['id']} failed rc={rc}")
        return None
    runs = sorted(V2_DIR.glob("*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0] if runs else None


def _update_pin(ckpt: Path) -> None:
    rel = ckpt.relative_to(ROOT) if ckpt.is_relative_to(ROOT) else ckpt
    V2_PIN.write_text(str(rel).replace("\\", "/") + "\n", encoding="utf-8")


def _load_manifest() -> dict:
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"runs": [], "best_v2_scripted": None}


def _save_manifest(m: dict) -> None:
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.eval_games % 2 != 0:
        print("--eval-games musi być parzyste")
        return 1
    if not _acquire_lock():
        return 1

    manifest = _load_manifest()
    best_pts = 0
    if manifest.get("best_v2_scripted"):
        best_pts = manifest["best_v2_scripted"].get("points", 0)

    session = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "eval_games": args.eval_games,
        "target_points": args.target_points,
        "results": [],
    }

    try:
        if not args.skip_delta and (args.only_config is None or args.only_config == "delta_v2"):
            ckpt = _read_pin() or sorted(
                V2_DIR.glob("*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True
            )[0]
            print(f"\n=== delta sweep na {ckpt.name} ===")
            sweep = _sweep_delta(ckpt, args.eval_games)
            entry = {"type": "delta_sweep", "id": "delta_v2", "sweep": sweep}
            session["results"].append(entry)
            b = sweep["best"]
            if b["points"] > best_pts:
                best_pts = b["points"]
                manifest["best_v2_scripted"] = b
                if not args.no_pin and b["delta"] == 0.020:
                    _update_pin(Path(b["checkpoint"]))
                print(f"  >> nowy best v2 (delta): {b['points']} pkt")

        if not args.skip_train:
            configs = TRAIN_CONFIGS
            if args.only_config and args.only_config != "delta_v2":
                configs = [c for c in TRAIN_CONFIGS if c["id"] == args.only_config]
                if not configs:
                    print(f"Nieznany config: {args.only_config}")
                    return 1

            for cfg in configs:
                print(f"\n=== train [{cfg['id']}] {cfg['desc']} ===")
                ckpt = _run_train(cfg)
                if ckpt is None:
                    continue
                print(f"  checkpoint -> {ckpt}")
                print(f"  eval vs scripted ({args.eval_games}g, delta=0.02)...")
                ev = _eval_scripted(ckpt, args.eval_games)
                print(
                    f"  W-D-L={ev['wins']}-{ev['draws']}-{ev['losses']}  "
                    f"pkt={ev['points']}:{ev['opp_points']}  val={ev.get('val_loss')}"
                )
                entry = {"type": "train", "config": cfg, "eval": ev}
                if ev["points"] >= best_pts - 2:
                    print("  delta sweep (obiecujący)...")
                    entry["delta_sweep"] = _sweep_delta(ckpt, args.eval_games)
                    ev = entry["delta_sweep"]["best"]
                session["results"].append(entry)

                if ev["points"] > best_pts:
                    best_pts = ev["points"]
                    manifest["best_v2_scripted"] = ev
                    if not args.no_pin:
                        _update_pin(Path(ev["checkpoint"]))
                    print(f"  >> nowy best v2: {ev['points']} pkt")
                    if ev["points"] >= args.target_points:
                        print(f"  >> potwierdzenie {args.confirm_games}g...")
                        confirm = _eval_scripted(
                            Path(ev["checkpoint"]), args.confirm_games, delta=ev["delta"]
                        )
                        entry["confirm_20g"] = confirm
                        print(
                            f"  confirm W-D-L={confirm['wins']}-{confirm['draws']}-"
                            f"{confirm['losses']} pkt={confirm['points']}"
                        )

        manifest["runs"].append(session)
        manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_manifest(manifest)
        print(f"\nManifest -> {MANIFEST}")
        if manifest.get("best_v2_scripted"):
            b = manifest["best_v2_scripted"]
            print(
                f"Najlepszy v2 vs scripted: {b['points']} pkt "
                f"(delta={b.get('delta')}, ckpt={Path(b['checkpoint']).parent.name})"
            )
        return 0
    finally:
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
