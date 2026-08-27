"""Faza 3 poszukiwań JEPA: recepta v1, on-policy, wybór ckpt po grze (nie MSE).

Uruchomienie:
  python scripts/continue_jepa_search.py
  python scripts/continue_jepa_search.py --only onpolicy_ft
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
from mag_bb.bots.loaders import load_formation_jepa, load_scripted  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.match import run_matchup  # noqa: E402

PY = sys.executable
V2_DIR = ROOT / "runs" / "jepa" / "v2"
V2_PIN = V2_DIR / "BEST_CHECKPOINT"
V1_BASELINE = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"
LOCK = V2_DIR / ".continue_jepa_search.lock"
MANIFEST = V2_DIR / "search_phase3_manifest.json"

STEPS = (
    {
        "id": "proxy_sweep_v1",
        "type": "proxy_sweep",
        "desc": "proxy_steps na ckpt v1 (bez treningu)",
        "checkpoint": V1_BASELINE,
        "proxy_steps": (2, 3, 4, 5),
    },
    {
        "id": "v1_recipe_scratch",
        "type": "train",
        "desc": "Replikacja v1: 40 najnowszych shardów, bez balance",
        "pre_record": None,
        "train": [
            "--max-shards", "40",
            "--max-samples", "12000",
            "--max-val-samples", "2000",
            "--epochs", "30",
            "--patience", "5",
            "--seed", "1",
        ],
    },
    {
        "id": "ft_v1_recipe",
        "type": "train",
        "desc": "Fine-tune v1, recepta v1 (40 shardów, bez balance), lr niski",
        "pre_record": None,
        "train": [
            "--resume", str(V1_BASELINE),
            "--max-shards", "40",
            "--max-samples", "12000",
            "--max-val-samples", "2000",
            "--epochs", "20",
            "--lr", "5e-5",
            "--patience", "5",
        ],
    },
    {
        "id": "onpolicy_ft",
        "type": "train",
        "desc": "Nagranie jepa vs scripted + fine-tune v1 z preferencją on-policy",
        "pre_record": ["formation-jepa", "scripted", "20"],
        "train": [
            "--resume", str(V1_BASELINE),
            "--max-shards", "45",
            "--prefer-substr", "formation-jepa",
            "--max-samples", "14000",
            "--max-val-samples", "2000",
            "--epochs", "20",
            "--lr", "8e-5",
            "--patience", "5",
        ],
    },
    {
        "id": "prefer_scripted60",
        "type": "train",
        "desc": "Fine-tune v1, 60 shardów z preferencją scripted",
        "pre_record": None,
        "train": [
            "--resume", str(V1_BASELINE),
            "--max-shards", "60",
            "--prefer-substr", "scripted_vs_scripted",
            "--max-samples", "16000",
            "--max-val-samples", "2500",
            "--epochs", "25",
            "--lr", "1e-4",
            "--patience", "6",
        ],
    },
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-games", type=int, default=12)
    p.add_argument("--confirm-games", type=int, default=20)
    p.add_argument("--target-points", type=int, default=31)
    p.add_argument("--delta", type=float, default=0.020)
    p.add_argument("--only", type=str, default=None, help="Id jednego kroku")
    p.add_argument("--skip-proxy", action="store_true")
    p.add_argument("--no-pin", action="store_true")
    return p.parse_args()


def _lock() -> bool:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            os.kill(int(LOCK.read_text().strip()), 0)
            print(f"Search już działa — {LOCK}")
            return False
        except (OSError, ValueError):
            LOCK.unlink(missing_ok=True)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    return True


def _unlock() -> None:
    LOCK.unlink(missing_ok=True)


def _eval_games(ckpt: Path, games: int, *, delta: float, proxy_steps: int = 3) -> dict:
    load_scripted()
    FormationJepaBot.register_bot(ckpt, delta_override=delta, proxy_steps=proxy_steps)
    jepa = FormationJepaBot()
    scripted = make_bot("scripted")
    s = run_matchup(jepa, scripted, games=games)
    pts = s.home_wins * 3 + s.draws
    opp = s.away_wins * 3 + s.draws
    return {
        "checkpoint": str(ckpt).replace("\\", "/"),
        "games": games,
        "delta": delta,
        "proxy_steps": proxy_steps,
        "wins": s.home_wins,
        "draws": s.draws,
        "losses": s.away_wins,
        "points": pts,
        "opp_points": opp,
        "td_diff": s.home_tds - s.away_tds,
    }


def _run_train(extra: list[str]) -> Path | None:
    cmd = [
        PY, "scripts/train_jepa.py",
        "--data", "data/jepa/transitions",
        "--out", str(V2_DIR),
        "--exclude-random",
    ] + extra
    print("+", " ".join(cmd), flush=True)
    if subprocess.call(cmd, cwd=ROOT) != 0:
        return None
    hits = sorted(V2_DIR.glob("*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0] if hits else None


def _record(home: str, away: str, games: int) -> int:
    cmd = [PY, "scripts/record_jepa_data.py", home, away, "--games", str(games)]
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def _game_pick_after_train(run_dir: Path, games: int, delta: float) -> tuple[Path, list[dict]]:
    """Porównaj best.pt i last.pt po wyniku w grze (nie val loss)."""
    candidates = [run_dir / "best.pt", run_dir / "last.pt"]
    best_ckpt = candidates[0]
    best_pts = -1
    rows = []
    for ckpt in candidates:
        if not ckpt.is_file():
            continue
        ev = _eval_games(ckpt, games, delta=delta)
        rows.append(ev)
        if ev["points"] > best_pts:
            best_pts = ev["points"]
            best_ckpt = ckpt
    return best_ckpt, rows


def _update_pin(ckpt: Path) -> None:
    rel = ckpt.relative_to(ROOT)
    V2_PIN.write_text(str(rel).replace("\\", "/") + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not _lock():
        return 1

    manifest = {}
    if MANIFEST.is_file():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    best_global = manifest.get("best_scripted") or {"points": 0}
    session = {"started_at": datetime.now().isoformat(timespec="seconds"), "steps": []}

    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if s["id"] == args.only]
        if not steps:
            print(f"Nieznany krok: {args.only}")
            _unlock()
            return 1
    if args.skip_proxy:
        steps = [s for s in steps if s.get("type") != "proxy_sweep"]

    try:
        for step in steps:
            print(f"\n========== {step['id']}: {step['desc']} ==========")
            entry: dict = {"id": step["id"], "desc": step["desc"]}

            if step["type"] == "proxy_sweep":
                ckpt = Path(step["checkpoint"])
                rows = []
                for ps in step["proxy_steps"]:
                    ev = _eval_games(ckpt, args.eval_games, delta=args.delta, proxy_steps=ps)
                    rows.append(ev)
                    print(f"  proxy_steps={ps}  pkt={ev['points']}:{ev['opp_points']}")
                best = max(rows, key=lambda r: (r["points"], r["td_diff"]))
                entry["results"] = rows
                entry["best"] = best
                if best["points"] > best_global.get("points", 0):
                    best_global = {**best, "step": step["id"], "note": "proxy only — ckpt v1"}
                    print(f"  >> lepszy wynik gry (proxy): {best['points']} pkt")

            elif step["type"] == "train":
                if step.get("pre_record"):
                    home, away, ng = step["pre_record"]
                    if home == "formation-jepa":
                        load_formation_jepa()
                    rc = _record(home, away, int(ng))
                    entry["record_rc"] = rc
                    if rc != 0:
                        print(f"  nagranie kod={rc} — kontynuuję trening")
                ckpt = _run_train(step["train"])
                if ckpt is None:
                    entry["error"] = "train_failed"
                    session["steps"].append(entry)
                    continue
                run_dir = ckpt.parent
                picked, pick_rows = _game_pick_after_train(run_dir, args.eval_games, args.delta)
                entry["train_dir"] = str(run_dir)
                entry["game_pick"] = pick_rows
                entry["picked_checkpoint"] = str(picked).replace("\\", "/")
                ev = _eval_games(picked, args.eval_games, delta=args.delta)
                entry["eval"] = ev
                print(f"  picked {picked.name}  pkt={ev['points']}:{ev['opp_points']} (12g)")

                if ev["points"] > best_global.get("points", 0):
                    best_global = {**ev, "step": step["id"]}
                    if not args.no_pin:
                        _update_pin(picked)
                    print(f"  >> nowy rekord: {ev['points']} pkt")
                    if ev["points"] >= args.target_points:
                        conf = _eval_games(picked, args.confirm_games, delta=args.delta)
                        entry["confirm"] = conf
                        print(f"  confirm {args.confirm_games}g: {conf['points']} pkt")

            session["steps"].append(entry)

        manifest["runs"] = manifest.get("runs", []) + [session]
        manifest["best_scripted"] = best_global
        manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nManifest -> {MANIFEST}")
        print(f"Best vs scripted: {best_global.get('points', '?')} pkt (step={best_global.get('step')})")
        return 0
    finally:
        _unlock()


if __name__ == "__main__":
    raise SystemExit(main())
