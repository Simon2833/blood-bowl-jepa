"""Dwa mecze pin kontra drefsante, każdy widoczny krok jako jedno zdjęcie.

Gra 1: my gospodarze. Gra 2: my goście. Jedna JVM.
Puste kliknięcia i ustawianie składu nie dostają klatki.
Pin i CHECKPOINT_SCRIPTED bez zmian.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import botbowl  # noqa: E402
from botbowl.core import load_arena  # noqa: E402

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.match import _load_teams  # noqa: E402
from mag_bb.viz.formation_plot import draw_step_frame, save_comparison_png  # noqa: E402

OUT = ROOT / "export" / "gra_krokami"


def _role(player) -> str:
    role = getattr(player, "position_type", None) or getattr(player, "role", None)
    text = str(role) if role is not None else "?"
    return text.replace("Role.", "")[:3]


def _shot(game, our_team) -> dict:
    opp = game.get_opp_team(our_team)
    rows = []
    for team in (game.state.home_team, game.state.away_team):
        side = "us" if team.team_id == our_team.team_id else "them"
        for player in team.players:
            if player.position is None:
                continue
            rows.append(
                {
                    "id": player.player_id,
                    "role": _role(player),
                    "x": int(player.position.x),
                    "y": int(player.position.y),
                    "side": side,
                    "up": bool(player.state.up),
                }
            )
    ball = game.get_ball_position()
    return {
        "players": rows,
        "ball": None if ball is None else (int(ball.x), int(ball.y)),
        "half": int(game.state.half),
        "us_turn": int(our_team.state.turn),
        "them_turn": int(opp.state.turn),
        "us_score": int(our_team.state.score),
        "them_score": int(opp.state.score),
    }


def _changed(before: dict, after: dict) -> bool:
    if before["ball"] != after["ball"]:
        return True
    prev = {row["id"]: (row["x"], row["y"], row["up"]) for row in before["players"]}
    now = {row["id"]: (row["x"], row["y"], row["up"]) for row in after["players"]}
    return prev != now


def _who(before: dict, after: dict) -> str:
    prev = {row["id"]: row for row in before["players"]}
    sides: set[str] = set()
    for row in after["players"]:
        old = prev.get(row["id"])
        if old is None or old["x"] != row["x"] or old["y"] != row["y"] or old["up"] != row["up"]:
            sides.add(row["side"])
    after_ids = {row["id"] for row in after["players"]}
    for row in before["players"]:
        if row["id"] not in after_ids:
            sides.add(row["side"])
    if sides == {"us"}:
        return "my"
    if sides == {"them"}:
        return "drefsante"
    if sides:
        return "oboje"
    return "pilka"


def _play(folder: Path, *, we_home: bool, lines: list[str]) -> tuple[int, int, int]:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    ours = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    if we_home:
        home_agent, away_agent, our_slot = ours, dref, "home"
    else:
        home_agent, away_agent, our_slot = dref, ours, "away"
    game = botbowl.Game(
        folder.name,
        team_home,
        team_away,
        home_agent,
        away_agent,
        config,
        arena=arena,
        ruleset=ruleset,
    )
    folder.mkdir(parents=True, exist_ok=True)
    saved = 0
    original = game._one_step

    def one_step(action):
        nonlocal saved
        before = _shot(game, game.state.home_team if our_slot == "home" else game.state.away_team)
        done = original(action)
        our_team = game.state.home_team if our_slot == "home" else game.state.away_team
        after = _shot(game, our_team)
        if game.state.round < 1 or not _changed(before, after):
            return done
        saved += 1
        who = _who(before, after)
        turn = after["us_turn"] if who == "my" else after["them_turn"]
        title = (
            f"krok {saved}, {who}, polowa {after['half']} tura {turn}, "
            f"my {after['us_score']} : drefsante {after['them_score']}"
        )
        figure = draw_step_frame(game, before, after, title=title)
        name = f"krok_{saved:04d}.png"
        save_comparison_png(folder / name, figure, dpi=90)
        lines.append(
            f"{folder.name}/{name} polowa {after['half']} tura {turn} {who}"
        )
        if saved % 25 == 0:
            print(f"KROK {folder.name} {saved}", flush=True)
        return done

    game._one_step = one_step
    game.init()
    our_team = game.state.home_team if our_slot == "home" else game.state.away_team
    opp = game.get_opp_team(our_team)
    us_score = int(our_team.state.score)
    them_score = int(opp.state.score)
    print(f"KONIEC {folder.name} krokow {saved} wynik {us_score}-{them_score}", flush=True)
    return saved, us_score, them_score


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    n1, a1, b1 = _play(OUT / "gra1", we_home=True, lines=lines)
    header = [f"gra1 krokow {n1} wynik {a1}-{b1}"]
    n2, a2, b2 = _play(OUT / "gra2", we_home=False, lines=lines)
    header.append(f"gra2 krokow {n2} wynik {a2}-{b2}")
    body = []
    split = n1
    body.extend(lines[:split])
    body.append(header[1])
    body.extend(lines[split:])
    text = "\n".join([header[0], *body]) + "\n"
    (OUT / "index.txt").write_text(text, encoding="utf-8")
    print("KONIEC indeks", OUT / "index.txt", flush=True)
    return 0 if n1 and n2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
