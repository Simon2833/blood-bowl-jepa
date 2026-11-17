"""Pętla pokoleń JEPA (self-play tour).

Nie jest to RL na 8117 akcjach. Uczy się tylko world model:
  record ~20g tour(champ) vs tour(prev) → train ~100 epok (mix shardów)
  → H2H 20g nowy vs stary → promocja tylko gdy nowy ma więcej PktT.

Nie nadpisuje runs/jepa/CHECKPOINT_SCRIPTED (pin turniejowy zostaje).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa_tour import register_tour_variant  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.jepa.recorder import record_match_transitions  # noqa: E402
from mag_bb.match import run_games  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=2, help="Ile pokoleń (nie licząc g00)")
    p.add_argument("--games", type=int, default=20, help="Mecze nagrania i H2H (parzyste)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=None,
        help="Startowy ckpt (domyślnie pin scripted / CHECKPOINT_SCRIPTED)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "jepa" / "selfplay",
        help="Katalog pokoleń (ckpt, logi, H2H)",
    )
    p.add_argument(
        "--buffer-dir",
        type=Path,
        default=ROOT / "data" / "jepa" / "selfplay" / "buffer",
        help="Replay buffer shardów do treningu",
    )
    p.add_argument(
        "--seed-data",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions",
        help="Opcjonalne stare shardy do miksu (jeśli istnieją)",
    )
    p.add_argument(
        "--seed-max-shards",
        type=int,
        default=0,
        help="Ile starych shardów z --seed-data w miksie (0=tylko self-play; kopiowanie 1.2GB/shard zatyka dysk)",
    )
    p.add_argument("--patience", type=int, default=5)
    p.add_argument(
        "--first-generation-index",
        type=int,
        default=1,
        help="Numer folderu gXX na start (np. 2 = dokończ po g01)",
    )
    p.add_argument(
        "--prev-ckpt",
        type=Path,
        default=None,
        help="Checkpoint gorszej generacji (pomiń = self-play champ vs champ)",
    )
    p.add_argument(
        "--train-max-shards",
        type=int,
        default=8,
        help="Limit shardów w train_jepa (każdy ~1GB)",
    )
    p.add_argument("--buffer-max-shards", type=int, default=12)
    p.add_argument(
        "--keep-gen-shards",
        action="store_true",
        help="Zostaw *.pt w gXX/shards (~1.2GB/mecz). Domyślnie prune po wkopiowaniu do bufora.",
    )
    p.add_argument(
        "--vs-v1-every",
        type=int,
        default=0,
        help="Co N pokoleń H2H champion vs kanon formation-jepa-tour (v1 pin); 0=wył.",
    )
    p.add_argument(
        "--vs-v1-games",
        type=int,
        default=100,
        help="Mecze w checku vs v1 (parzyste)",
    )
    p.add_argument("--dry-run", action="store_true", help="Tylko rejestracja dwóch wariantów")
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Po nagraniu nie trenuj (debug)",
    )
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Po treningu nie rób H2H (debug)",
    )
    return p.parse_args()


def _pkt(wins: int, draws: int) -> int:
    return 3 * wins + draws


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink (0 extra GB) — shard JEPA ma ~1.2GB."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_shards(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for shard in sorted(src_dir.glob("*.pt")):
        dest = dst_dir / shard.name
        if dest.is_file():
            continue
        _link_or_copy(shard, dest)
        n += 1
    return n


def _cap_buffer(buffer_dir: Path, max_shards: int) -> None:
    shards = sorted(buffer_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in shards[max_shards:]:
        stale.unlink(missing_ok=True)


def _prune_dir_shards(shards_dir: Path) -> int:
    n = 0
    for shard in shards_dir.glob("*.pt"):
        shard.unlink(missing_ok=True)
        n += 1
    return n


def _seed_buffer(seed_data: Path, buffer_dir: Path, max_shards: int) -> int:
    if not seed_data.is_dir():
        return 0
    buffer_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in buffer_dir.glob("*.pt")}
    candidates = sorted(seed_data.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    n = 0
    for shard in candidates:
        if n >= max_shards:
            break
        if shard.name in existing:
            continue
        _link_or_copy(shard, buffer_dir / shard.name)
        n += 1
    return n


def _latest_best(train_root: Path) -> Path:
    cands = sorted(train_root.glob("*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"Brak best.pt w {train_root}")
    return cands[0]


def _write_champion_pin(out_dir: Path, ckpt: Path) -> None:
    pin = out_dir / "CHAMPION"
    try:
        rel = ckpt.resolve().relative_to(ROOT)
    except ValueError:
        rel = ckpt
    pin.write_text(str(rel).replace("\\", "/") + "\n", encoding="utf-8")


def _train_generation(
    *,
    buffer_dir: Path,
    train_out: Path,
    epochs: int,
    patience: int,
    resume: Path,
    max_shards: int,
) -> Path:
    train_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_jepa.py"),
        "--data",
        str(buffer_dir),
        "--out",
        str(train_out),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--resume",
        str(resume),
        "--exclude-random",
        "--max-shards",
        str(max_shards),
    ]
    log("Trening: " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        raise RuntimeError(f"train_jepa.py exit {rc}")
    return _latest_best(train_out)


def _h2h_vs_v1(champion_ckpt: Path, games: int, bot_id: str) -> dict:
    from mag_bb.bots.registry import make_bot  # noqa: E402

    champ_cls = register_tour_variant(bot_id, champion_ckpt)
    champ = champ_cls()
    v1 = make_bot("formation-jepa-tour")
    log(f"Check vs v1: {games}g {champ.name} vs {v1.name}")
    row = _h2h(champ, v1, games)
    row["champ_ckpt"] = str(champion_ckpt).replace("\\", "/")
    row["vs"] = "formation-jepa-tour"
    row["champ_pkt"] = row.pop("new_pkt")
    row["v1_pkt"] = row.pop("old_pkt")
    row["champ_wdl"] = row.pop("new_wdl")
    row["margin_pkt"] = row["champ_pkt"] - row["v1_pkt"]
    return row


def _h2h(new_agent, old_agent, games: int) -> dict:
    outcomes = run_games(
        new_agent,
        old_agent,
        games=games,
        verbose=True,
        quiet=False,
        progress_prefix="H2H",
    )
    wins = sum(1 for o in outcomes if o.result == "W")
    losses = sum(1 for o in outcomes if o.result == "L")
    draws = sum(1 for o in outcomes if o.result == "D")
    new_pts = _pkt(wins, draws)
    old_pts = _pkt(losses, draws)
    return {
        "games": games,
        "new_wdl": [wins, draws, losses],
        "new_pkt": new_pts,
        "old_pkt": old_pts,
        "promoted": new_pts > old_pts,
        "results": [
            {"i": o.game_index, "result": o.result, "score": f"{o.score_a}-{o.score_b}"}
            for o in outcomes
        ],
    }


def _dry_run(init_ckpt: Path) -> int:
    a = register_tour_variant("jepa-tour-dry-a", init_ckpt)
    b = register_tour_variant("jepa-tour-dry-b", init_ckpt)
    bot_a, bot_b = a(), b()
    log(f"dry-run A: id={a.BOT_ID} ckpt={a.CHECKPOINT} name={bot_a.name}")
    log(f"dry-run B: id={b.BOT_ID} ckpt={b.CHECKPOINT} name={bot_b.name}")
    if a.BOT_ID == b.BOT_ID:
        raise RuntimeError("BOT_ID wariantów nie może być identyczne")
    if a is b:
        raise RuntimeError("Oczekiwano dwóch klas")
    log("dry-run OK: dwa warianty tour zarejestrowane")
    return 0


def main() -> int:
    args = parse_args()
    if args.games % 2 != 0 or args.games <= 0:
        print(" --games musi być parzyste i > 0")
        return 1
    if args.generations < 1:
        print(" --generations >= 1")
        return 1

    init_ckpt = resolve_jepa_checkpoint(args.init_ckpt, pin="scripted")
    log(f"Init ckpt (nie ruszamy CHECKPOINT_SCRIPTED): {init_ckpt}")

    if args.dry_run:
        return _dry_run(init_ckpt)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer_dir = args.buffer_dir
    buffer_dir.mkdir(parents=True, exist_ok=True)

    seeded = _seed_buffer(args.seed_data, buffer_dir, args.seed_max_shards)
    if seeded:
        log(f"Bufor: dodano {seeded} starych shardów z {args.seed_data}")

    champion = init_ckpt
    prev_ckpt: Path | None = (
        resolve_jepa_checkpoint(args.prev_ckpt) if args.prev_ckpt is not None else None
    )
    first = args.first_generation_index
    last = first + args.generations - 1
    summary = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "init_ckpt": str(init_ckpt).replace("\\", "/"),
        "games": args.games,
        "epochs": args.epochs,
        "generations": args.generations,
        "first_generation_index": first,
        "pin_scripted_untouched": True,
        "history": [],
        "vs_v1_checks": [],
    }
    summary_path = out_dir / "summary.json"
    if first > 1 and summary_path.is_file():
        try:
            prior = json.loads(summary_path.read_text(encoding="utf-8"))
            prior_hist = prior.get("history")
            if isinstance(prior_hist, list):
                summary["history"] = prior_hist
                summary["resumed"] = True
            prior_v1 = prior.get("vs_v1_checks")
            if isinstance(prior_v1, list):
                summary["vs_v1_checks"] = prior_v1
        except (OSError, json.JSONDecodeError):
            pass

    for gen in range(first, last + 1):
        gen_dir = out_dir / f"g{gen:02d}"
        shards_dir = gen_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        log(f"=== pokolenie {gen} (do {last}) champ={champion} ===")

        champ_cls = register_tour_variant(f"jepa-tour-champ-g{gen:02d}", champion)
        if prev_ckpt is None:
            home = champ_cls()
            away = champ_cls()
            opp = "self"
        else:
            prev_cls = register_tour_variant(f"jepa-tour-prev-g{gen:02d}", prev_ckpt)
            home = champ_cls()
            away = prev_cls()
            opp = "prev"

        log(f"Nagranie {args.games}g ({home.name} vs {away.name}, opp={opp})")
        saved = record_match_transitions(
            home,
            away,
            games=args.games,
            out_dir=shards_dir,
        )
        copied = _copy_shards(shards_dir, buffer_dir)
        _cap_buffer(buffer_dir, args.buffer_max_shards)
        log(f"Bufor: +{copied} shardów, łącznie {len(list(buffer_dir.glob('*.pt')))}")
        if not args.keep_gen_shards:
            pruned = _prune_dir_shards(shards_dir)
            log(f"Prune {shards_dir.name}: usunięto {pruned} (hardlinki zostają w buforze)")

        row: dict = {
            "generation": gen,
            "opponent": opp,
            "champ_ckpt": str(champion).replace("\\", "/"),
            "prev_ckpt": None if prev_ckpt is None else str(prev_ckpt).replace("\\", "/"),
            "recorded_shards": [str(p.name) for p in saved],
        }

        if args.skip_train:
            log("Pominięto trening (--skip-train)")
            row["skipped"] = "train"
            summary["history"].append(row)
            (gen_dir / "generation.json").write_text(
                json.dumps(row, indent=2), encoding="utf-8"
            )
            continue

        train_out = gen_dir / "train"
        new_ckpt = _train_generation(
            buffer_dir=buffer_dir,
            train_out=train_out,
            epochs=args.epochs,
            patience=args.patience,
            resume=champion,
            max_shards=args.train_max_shards,
        )
        row["new_ckpt"] = str(new_ckpt).replace("\\", "/")

        if args.skip_eval:
            log("Pominięto H2H (--skip-eval); nowy ckpt bez promocji")
            row["skipped"] = "eval"
            summary["history"].append(row)
            (gen_dir / "generation.json").write_text(
                json.dumps(row, indent=2), encoding="utf-8"
            )
            continue

        new_cls = register_tour_variant(f"jepa-tour-new-g{gen:02d}", new_ckpt)
        old_cls = register_tour_variant(f"jepa-tour-old-g{gen:02d}", champion)
        log(f"H2H {args.games}g: nowy vs stary")
        h2h = _h2h(new_cls(), old_cls(), args.games)
        row["h2h"] = h2h
        row["promoted"] = bool(h2h["promoted"])

        if h2h["promoted"]:
            log(
                f"PROMOCJA g{gen:02d}: nowy {h2h['new_pkt']} > stary {h2h['old_pkt']} "
                f"WDL={h2h['new_wdl']}"
            )
            prev_ckpt = champion
            champion = new_ckpt
        else:
            log(
                f"BEZ promocji g{gen:02d}: nowy {h2h['new_pkt']} <= stary {h2h['old_pkt']} "
                f"(remis zostawia starą). WDL={h2h['new_wdl']}"
            )

        row["champion_after"] = str(champion).replace("\\", "/")
        (gen_dir / "generation.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )
        summary["history"].append(row)
        _write_champion_pin(out_dir, champion)

        if (
            args.vs_v1_every > 0
            and (gen - first + 1) % args.vs_v1_every == 0
            and args.vs_v1_games > 0
        ):
            if args.vs_v1_games % 2 != 0:
                log("Pominięto vs-v1: --vs-v1-games musi być parzyste")
            else:
                v1_row = {
                    "generation": gen,
                    **_h2h_vs_v1(
                        Path(champion),
                        args.vs_v1_games,
                        f"jepa-tour-vs-v1-g{gen:02d}",
                    ),
                }
                summary["vs_v1_checks"].append(v1_row)
                (out_dir / "vs_v1_checks.json").write_text(
                    json.dumps(summary["vs_v1_checks"], indent=2), encoding="utf-8"
                )
                log(
                    f"vs v1 po g{gen:02d}: champ {v1_row['champ_pkt']} vs v1 {v1_row['v1_pkt']} "
                    f"(margin {v1_row['margin_pkt']}) WDL={v1_row['champ_wdl']}"
                )

    summary["champion"] = str(champion).replace("\\", "/")
    summary["same_as_init"] = Path(champion).resolve() == init_ckpt.resolve()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Koniec pętli. Champion={champion}")
    log(f"Pin selfplay: {out_dir / 'CHAMPION'} (CHECKPOINT_SCRIPTED nietknięty)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
