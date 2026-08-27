"""Szukaj konfiguracji formation-jepa-dref z serią N wygranych z rzędu vs drefsante."""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: E402
from mag_bb.agents.formation_jepa_dref import FormationJepaDrefBot  # noqa: E402
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache  # noqa: E402
from mag_bb.bots.loaders import load_drefsante  # noqa: E402
from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402
from mag_bb.match import max_win_streak, run_games  # noqa: E402

LOCK_FILE = ROOT / "runs" / "eval" / ".seek_dref_streak.lock"

CONFIG_GRID: list[dict] = [
    {"blend_weight": 2.0, "max_formation_moves": 3, "min_path_prob": 0.22, "proxy_steps": 5},
    {"blend_weight": 2.5, "max_formation_moves": 3, "min_path_prob": 0.20, "proxy_steps": 5},
    {"blend_weight": 3.0, "max_formation_moves": 3, "min_path_prob": 0.18, "proxy_steps": 7},
    {
        "pick_mode": "jepa_max",
        "delta_override": 0.003,
        "top_k": 6,
        "max_formation_moves": 3,
        "min_path_prob": 0.20,
        "proxy_steps": 5,
    },
    {
        "pick_mode": "blend",
        "blend_weight": 3.5,
        "max_formation_moves": 3,
        "min_path_prob": 0.15,
        "proxy_steps": 7,
        "top_k": 6,
    },
    {
        "pick_mode": "blend",
        "blend_weight": 2.0,
        "max_formation_moves": 4,
        "min_path_prob": 0.18,
        "proxy_steps": 5,
        "top_k": 6,
    },
]

# Faza 2 — warianty z tune_vs_drefsante + rozszerzenie najlepszego (cfg 6, max_streak=2)
CONFIG_GRID_PHASE2: list[dict] = [
  # tie_break (nie było w fazie 1)
    {
        "pick_mode": "tie_break",
        "delta_override": 0.005,
        "top_k": 6,
        "max_formation_moves": 3,
        "min_path_prob": 0.22,
        "proxy_steps": 5,
    },
    {
        "pick_mode": "tie_break",
        "delta_override": 0.010,
        "top_k": 6,
        "max_formation_moves": 4,
        "min_path_prob": 0.18,
        "proxy_steps": 5,
    },
  # blend lekki (tune: jepa-blend-w1.0 / w1.5) na parametrach dref
    {
        "pick_mode": "blend",
        "blend_weight": 1.0,
        "top_k": 6,
        "max_formation_moves": 2,
        "min_path_prob": 0.28,
        "proxy_steps": 5,
    },
    {
        "pick_mode": "blend",
        "blend_weight": 1.5,
        "top_k": 6,
        "max_formation_moves": 2,
        "min_path_prob": 0.25,
        "proxy_steps": 5,
    },
  # rozszerzenie najlepszego cfg6 (2.0, 4 ruchy)
    {
        "pick_mode": "blend",
        "blend_weight": 2.5,
        "max_formation_moves": 4,
        "min_path_prob": 0.18,
        "proxy_steps": 5,
        "top_k": 6,
    },
    {
        "pick_mode": "blend",
        "blend_weight": 2.0,
        "max_formation_moves": 5,
        "min_path_prob": 0.15,
        "proxy_steps": 5,
        "top_k": 6,
    },
    {
        "pick_mode": "blend",
        "blend_weight": 2.0,
        "max_formation_moves": 4,
        "min_path_prob": 0.12,
        "proxy_steps": 7,
        "top_k": 6,
    },
  # jepa_max agresywniej
    {
        "pick_mode": "jepa_max",
        "delta_override": 0.001,
        "top_k": 6,
        "max_formation_moves": 4,
        "min_path_prob": 0.18,
        "proxy_steps": 5,
    },
    {
        "pick_mode": "jepa_max",
        "delta_override": 0.008,
        "top_k": 6,
        "max_formation_moves": 4,
        "min_path_prob": 0.15,
        "proxy_steps": 7,
    },
  # ekstremalny blend
    {
        "pick_mode": "blend",
        "blend_weight": 4.0,
        "max_formation_moves": 3,
        "min_path_prob": 0.12,
        "proxy_steps": 7,
        "top_k": 6,
    },
    {
        "pick_mode": "blend",
        "blend_weight": 3.0,
        "max_formation_moves": 4,
        "min_path_prob": 0.15,
        "proxy_steps": 7,
        "top_k": 6,
    },
  # formation-jepa (tie_break δ=0.02) na ckpt drefsante — nie było w seek
    {
        "bot": "formation-jepa",
        "pick_mode": "tie_break",
        "delta_override": 0.020,
        "top_k": 3,
        "max_formation_moves": 1,
        "min_path_prob": 0.33,
        "proxy_steps": 3,
    },
]

ALL_GRIDS = {
    1: CONFIG_GRID,
    2: CONFIG_GRID_PHASE2,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streak", type=int, default=3, help="Wymagana liczba wygranych z rzędu")
    p.add_argument("--max-games", type=int, default=40, help="Maks. meczy na konfigurację")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--only-config",
        type=int,
        default=None,
        metavar="N",
        help="Tylko konfiguracja N w wybranej fazie",
    )
    p.add_argument(
        "--phase",
        type=int,
        choices=(1, 2),
        default=1,
        help="1=grid początkowy (6 cfg), 2=nowe warianty (12 cfg)",
    )
    return p.parse_args()


@contextmanager
def _single_instance_lock():
    """Jeden seek na raz — unikaj dwóch terminali z tym samym jobem."""
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.is_file():
        other = LOCK_FILE.read_text(encoding="utf-8").strip()
        raise SystemExit(
            f"seek_dref_streak juz dziala (lock: {LOCK_FILE}).\n"
            f"  {other}\n"
            "Zatrzymaj poprzedni proces albo usun lock jesli proces umarl."
        )
    LOCK_FILE.write_text(
        f"pid={__import__('os').getpid()} started={datetime.now().isoformat(timespec='seconds')}\n",
        encoding="utf-8",
    )
    try:
        yield
    finally:
        LOCK_FILE.unlink(missing_ok=True)


def _register_and_make(ckpt: Path, kw: dict):
    clear_jepa_scorer_cache()
    bot_kind = kw.pop("bot", "formation-jepa-dref")
    if bot_kind == "formation-jepa":
        FormationJepaBot.register_bot(ckpt, **kw)
        return FormationJepaBot()
    FormationJepaDrefBot.register_bot(ckpt, **kw)
    return FormationJepaDrefBot()


def _streak_window(outcomes, streak: int) -> list[dict] | None:
    cur: list[dict] = []
    for o in outcomes:
        if o.result == "W":
            cur.append(
                {
                    "game_index": o.game_index,
                    "score": f"{o.score_a}-{o.score_b}",
                    "cas": f"{o.cas_a_inflicted}:{o.cas_b_inflicted}",
                }
            )
            if len(cur) >= streak:
                return cur[-streak:]
        else:
            cur = []
    return None


def main() -> int:
    args = parse_args()
    with _single_instance_lock():
        return _run(args)


def _run(args: argparse.Namespace) -> int:
    ckpt = resolve_jepa_checkpoint(args.checkpoint, pin="best")
    load_drefsante()
    dref = make_bot("drefsante")

    grid = list(ALL_GRIDS[args.phase])
    phase_label = f"faza {args.phase}"
    if args.only_config is not None:
        if not 1 <= args.only_config <= len(grid):
            print(f"Blad: --only-config musi byc 1..{len(grid)} (faza {args.phase})")
            return 1
        grid = [grid[args.only_config - 1]]

    print(
        f"Checkpoint: {ckpt.parent.name}  cel: {args.streak}W z rzędu  "
        f"max_games={args.max_games}  {phase_label}  konfiguracji={len(grid)}\n"
    )
    print(
        "Uwaga: po {g} meczach licznik wraca do 1 — to NASTĘPNA konfiguracja, nie restart.\n".format(
            g=args.max_games
        )
    )

    best_overall: dict | None = None
    found: dict | None = None

    for idx, kw_raw in enumerate(grid):
        kw = dict(kw_raw)
        cfg_num = (args.only_config if args.only_config else idx + 1)
        cfg_total = len(ALL_GRIDS[args.phase])
        agent = _register_and_make(ckpt, kw)
        label = kw.get("pick_mode", "blend") + " " + json.dumps(kw, sort_keys=True)
        print(f"=== {phase_label} konfig {cfg_num}/{cfg_total}: {label}")

        outcomes = run_games(
            agent,
            dref,
            games=args.max_games,
            verbose=not args.quiet,
            quiet=args.quiet,
            progress_prefix=f"[f{args.phase} cfg {cfg_num}/{cfg_total}]",
        )
        wins = sum(1 for o in outcomes if o.result == "W")
        streak = max_win_streak(outcomes)
        row = {
            "phase": args.phase,
            "config": kw_raw,
            "games": len(outcomes),
            "wins": wins,
            "draws": sum(1 for o in outcomes if o.result == "D"),
            "losses": sum(1 for o in outcomes if o.result == "L"),
            "max_streak": streak,
            "win_rate": wins / len(outcomes) if outcomes else 0.0,
        }
        print(
            f"  -> W-D-L={row['wins']}-{row['draws']}-{row['losses']}  "
            f"max_streak={streak}  win_rate={row['win_rate']:.0%}\n"
        )

        if best_overall is None or row["max_streak"] > best_overall["max_streak"] or (
            row["max_streak"] == best_overall["max_streak"] and row["wins"] > best_overall["wins"]
        ):
            best_overall = row

        window = _streak_window(outcomes, args.streak)
        if window:
            found = {
                **row,
                "streak_games": window,
                "checkpoint": str(ckpt),
            }
            print(f"*** ZNALEZIONO {args.streak} WYGRANE Z RZĘDU ***")
            break

    out = args.out or ROOT / "runs" / "eval" / f"dref_streak_phase{args.phase}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "phase": args.phase,
        "target_streak": args.streak,
        "checkpoint": str(ckpt),
        "found": found,
        "best_overall": best_overall,
        "configs_tried": idx + 1,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Zapisano -> {out}")

    if found:
        pin = ROOT / "runs" / "eval" / "dref_streak_config.json"
        pin.write_text(
            json.dumps(
                {
                    "config": found["config"],
                    "checkpoint": found["checkpoint"],
                    "streak_games": found["streak_games"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Konfiguracja serii -> {pin}")
        return 0

    print(
        f"Brak serii {args.streak}W — najlepszy max_streak="
        f"{best_overall['max_streak'] if best_overall else 0}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
