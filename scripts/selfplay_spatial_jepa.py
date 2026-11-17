"""Self-play spatial JEPA. Promocja tylko gdy nowe pokolenie ma więcej punktów od poprzedniego.

Nie gra z drefsante. Nie rusza CHECKPOINT_SCRIPTED ani pinu formation-jepa-tour.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.spatial_tour import make_spatial_bot  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.jepa.recorder import record_match_transitions  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--games", type=int, default=20, help="Dwudziestka decyduje o pokoleniu. Ósemka nie.")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--until", type=str, default="05:00", help="Lokalna godzina stopu, np. 05:00")
    p.add_argument("--first", type=int, default=0, help="Numer gXX. 0 = następny wolny")
    p.add_argument("--seed-ckpt", type=Path, default=ROOT / "runs" / "jepa" / "spatial_selfplay" / "g00" / "best.pt")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "jepa" / "spatial_selfplay")
    p.add_argument("--seed-data", type=Path, default=ROOT / "data" / "jepa" / "transitions")
    p.add_argument("--buffer-keep", type=int, default=6)
    return p.parse_args()


def _pkt(wins: int, draws: int) -> int:
    return 3 * wins + draws


def _h2h(new_agent, old_agent, games: int) -> dict:
    outcomes = run_games(new_agent, old_agent, games=games, verbose=False, quiet=True, progress_prefix="H2H")
    wins = sum(1 for o in outcomes if o.result == "W")
    losses = sum(1 for o in outcomes if o.result == "L")
    draws = games - wins - losses
    td_for = sum(o.score_a for o in outcomes) / games
    td_against = sum(o.score_b for o in outcomes) / games
    return {
        "games": games,
        "new_wdl": [wins, draws, losses],
        "new_pkt": _pkt(wins, draws),
        "old_pkt": _pkt(losses, draws),
        "td": [round(td_for, 3), round(td_against, 3)],
        "promoted": _pkt(wins, draws) > _pkt(losses, draws),
    }


def _train(buffer: Path, out: Path, epochs: int, resume: Path, lr: float) -> Path | None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_spatial_jepa.py"),
        "--data", str(buffer),
        "--out", str(out),
        "--epochs", str(epochs),
        "--resume", str(resume),
        "--lr", str(lr),
        "--freeze-encoder",
        "--only-substr", "",
        "--max-shards", "4",
        "--max-samples", "1500",
    ]
    log("Trening: " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT))
    best = out / "best.pt"
    hold_path = out / "holdout.json"
    if rc != 0 or not best.is_file() or not hold_path.is_file():
        log(f"Trening bez wagi, exit {rc}")
        return None
    report = json.loads(hold_path.read_text(encoding="utf-8"))
    if not report.get("passes"):
        log(f"Holdout odrzuca pokolenie: {report}")
        return None
    return best


def _deadline(hhmm: str) -> datetime:
    hour, minute = (int(x) for x in hhmm.split(":"))
    stop = datetime.now().replace(hour=hour, minute=minute, second=0, microsecond=0)
    if stop <= datetime.now():
        stop += timedelta(days=1)
    return stop


def _ahead(row: dict) -> bool:
    wins, _draws, losses = row["new_wdl"]
    td_for, td_against = row["td"]
    if wins > losses:
        return True
    if wins == losses and td_for > td_against:
        return True
    return False


def _clear_gap(row: dict) -> bool:
    return abs(row["new_pkt"] - row["old_pkt"]) >= 6


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        dst.hardlink_to(src)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def _seed_scripted(seed_data: Path, buffer: Path, n: int = 2) -> None:
    files = sorted(seed_data.glob("scripted_vs_scripted_*.pt"))
    for shard in files[:n]:
        _link(shard, buffer / shard.name)


def _cap_buffer(buffer: Path, keep: int) -> None:
    protected = [p for p in buffer.glob("*.pt") if "scripted_vs_scripted" in p.name]
    rest = [p for p in buffer.glob("*.pt") if p not in protected]
    rest.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in rest[keep:]:
        stale.unlink(missing_ok=True)


def _next_gen(out: Path, first: int) -> int:
    if first > 0:
        return first
    nums = []
    for path in out.glob("g*"):
        try:
            nums.append(int(path.name[1:]))
        except ValueError:
            continue
    return max(nums, default=0) + 1


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0:
        print("--games parzyste")
        return 1
    seed = args.seed_ckpt
    if not seed.is_file():
        print(f"Brak seed {seed}. Najpierw train_spatial_jepa.py")
        return 1
    hold = seed.parent / "holdout.json"
    if hold.is_file():
        report = json.loads(hold.read_text(encoding="utf-8"))
        if not report.get("passes"):
            print(f"Seed nie widzi planszy: {report}")
            return 2
    args.out.mkdir(parents=True, exist_ok=True)
    buffer = args.out / "buffer"
    buffer.mkdir(parents=True, exist_ok=True)
    _seed_scripted(args.seed_data, buffer)
    _cap_buffer(buffer, args.buffer_keep)
    stop = _deadline(args.until)
    champion = seed
    summary_path = args.out / "summary.json"
    summary = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": str(seed).replace("\\", "/"),
        "until": stop.isoformat(timespec="minutes"),
        "games": args.games,
        "vs": "previous spatial generation",
        "drefsante": False,
        "pin_untouched": True,
        "history": [],
    }
    if summary_path.is_file():
        try:
            prior = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prior.get("history"), list):
                summary["history"] = prior["history"]
        except (OSError, json.JSONDecodeError):
            pass
    start_gen = _next_gen(args.out, args.first)
    log(f"Pętla do {stop:%Y-%m-%d %H:%M}, od g{start_gen:02d}, mecze {args.games}")
    for gen in range(start_gen, start_gen + args.generations):
        if datetime.now() >= stop:
            log("Stop: minęła godzina końca")
            break
        gen_dir = args.out / f"g{gen:02d}"
        shards_dir = gen_dir / "shards"
        log(f"=== spatial g{gen:02d} nagranie {args.games}g przeciwko sobie ===")
        home = make_spatial_bot(f"spatial-rec-a-{gen}", champion)
        away = make_spatial_bot(f"spatial-rec-b-{gen}", champion)
        record_match_transitions(home, away, games=args.games, out_dir=shards_dir)
        for shard in list(shards_dir.glob("*.pt")):
            _link(shard, buffer / shard.name)
            shard.unlink(missing_ok=True)
            _cap_buffer(buffer, args.buffer_keep)
        new_ckpt = _train(buffer, gen_dir / "train", args.epochs, champion, args.lr)
        row: dict = {
            "generation": gen,
            "games": args.games,
            "champ_before": str(champion).replace("\\", "/"),
        }
        if new_ckpt is None:
            row["promoted"] = False
            row["reason"] = "holdout"
            log(f"BEZ promocji g{gen:02d}: holdout")
        else:
            series = []
            h2h = _h2h(
                make_spatial_bot(f"spatial-new-{gen}", new_ckpt),
                make_spatial_bot(f"spatial-old-{gen}", champion),
                args.games,
            )
            series.append(h2h)
            need_second = not _clear_gap(h2h)
            if need_second and datetime.now() < stop:
                log(f"g{gen:02d} seria 1 nierozstrzygnięta {h2h['new_wdl']} TD {h2h['td']}, druga dwudziestka")
                h2h_b = _h2h(
                    make_spatial_bot(f"spatial-newb-{gen}", new_ckpt),
                    make_spatial_bot(f"spatial-oldb-{gen}", champion),
                    args.games,
                )
                series.append(h2h_b)
            ahead_n = sum(1 for s in series if _ahead(s))
            promoted = ahead_n > len(series) / 2
            row["h2h"] = series
            row["new_ckpt"] = str(new_ckpt).replace("\\", "/")
            row["promoted"] = promoted
            if promoted:
                log(f"PROMOCJA g{gen:02d}: serie {[s['new_wdl'] for s in series]} TD {[s['td'] for s in series]}")
                champion = new_ckpt
            else:
                log(f"BEZ promocji g{gen:02d}: serie {[s['new_wdl'] for s in series]} TD {[s['td'] for s in series]}")
        row["champion"] = str(champion).replace("\\", "/")
        summary["history"].append(row)
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "generation.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        summary["champion"] = str(champion).replace("\\", "/")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (args.out / "CHAMPION").write_text(str(champion).replace("\\", "/") + "\n", encoding="utf-8")
    log(f"Champion spatial: {champion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
