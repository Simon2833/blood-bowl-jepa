"""Jeden mecz pin kontra drefsante: JSONL kroku i PNG z nosicielem.

Pin i CHECKPOINT_SCRIPTED bez zmian. Jedna JVM.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import botbowl  # noqa: E402
from botbowl.core import load_arena  # noqa: E402

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.match import _load_teams  # noqa: E402
from mag_bb.trace.steps import attach_plan_trace, hook_game, losses_from  # noqa: E402
from mag_bb.viz.formation_plot import draw_step_frame, save_comparison_png  # noqa: E402

OUT = ROOT / "export" / "gra_slad"


def play(folder: Path) -> tuple[int, int, int, list[dict]]:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    ours = make_bot("formation-jepa-tour")
    attach_plan_trace(ours)
    dref = make_bot("drefsante")
    game = botbowl.Game(
        folder.name,
        team_home,
        team_away,
        ours,
        dref,
        config,
        arena=arena,
        ruleset=ruleset,
    )
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def on_step(row, before, after):
        row["game"] = folder.name
        row["step"] = len(rows) + 1
        who = "my" if row["actor"] == "us" else "drefsante"
        title = (
            f"krok {row['step']}, {who}, {row['source']}, {row['action']}, "
            f"pilka {row['poss_after']}, polowa {after['half']} tura {after['us_turn']}, "
            f"my {after['us_score']} : drefsante {after['them_score']}"
        )
        figure = draw_step_frame(game, before, after, title=title)
        name = f"krok_{row['step']:04d}.png"
        save_comparison_png(folder / name, figure, dpi=90)
        row["png"] = f"{folder.name}/{name}"
        rows.append(row)
        if row["step"] % 25 == 0:
            print(f"KROK {folder.name} {row['step']}", flush=True)

    hook_game(game, ours, on_step, we_home=True)
    game.init()
    us_score = int(game.state.home_team.state.score)
    them_score = int(game.state.away_team.state.score)
    print(f"KONIEC {folder.name} krokow {len(rows)} wynik {us_score}-{them_score}", flush=True)
    return len(rows), us_score, them_score, rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n, us, them, rows = play(OUT / "gra1")
    path = OUT / "kroki.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    lost = losses_from(rows)
    lines = [
        f"gra1 krokow {n} wynik {us}-{them} utrat {len(lost)}",
        "Zloty pierscien na PNG to nosiciel. JSONL: akcja, poss_before/after, source.",
    ]
    for row in lost:
        lines.append(
            f"utrata krok {row['step']} polowa {row['half']} tura {row['us_turn']} "
            f"{row['cause']} zrodlo {row['source']} akcja {row['action']} "
            f"rola {row['role']} nosiciel {row['is_carrier']} "
            f"pol {row['path_len']} gfi {row['gfi']}"
        )
    (OUT / "index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("KONIEC indeks", OUT / "index.txt", flush=True)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
