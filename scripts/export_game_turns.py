"""Pięć meczów pin kontra drefsante: jedno zdjęcie na turę jednej strony.

Nieparzyste: my gospodarze. Parzyste: my goście. Jedna JVM.
Na zdjęciu są wszystkie przesunięcia strony, która ma turę.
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
from mag_bb.viz.formation_plot import draw_side_turn, save_comparison_png  # noqa: E402

OUT = ROOT / "export" / "gra_turami"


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


def _arrows(before: dict, after: dict) -> list[dict]:
    prev = {row["id"]: row for row in before["players"]}
    found = []
    for row in after["players"]:
        old = prev.get(row["id"])
        if old is None or (old["x"] == row["x"] and old["y"] == row["y"]):
            continue
        found.append(
            {
                "x0": old["x"],
                "y0": old["y"],
                "x1": row["x"],
                "y1": row["y"],
                "side": row["side"],
                "id": row["id"],
            }
        )
    return found


def _ball_arrow(before: dict, after: dict):
    start = before["ball"]
    end = after["ball"]
    if start is None or end is None or start == end:
        return None
    return (start, end)


def _play(
    folder: Path,
    *,
    we_home: bool,
    lines: list[str],
    bot_id: str = "formation-jepa-tour",
) -> tuple[int, int, int]:
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    ours = make_bot(bot_id)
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
    open_turn: dict | None = None
    skip_until_turn = False
    original = game._one_step

    def our_team():
        return game.state.home_team if our_slot == "home" else game.state.away_team

    def proc_name() -> str:
        if game.state.stack.is_empty():
            return ""
        return type(game.state.stack.peek()).__name__

    def flush() -> None:
        nonlocal saved, open_turn
        turn = open_turn
        open_turn = None
        if turn is None or not turn["changed"]:
            return
        saved += 1
        who = "my" if turn["side"] == "us" else "drefsante"
        end = turn["end"]
        scored = (
            end["us_score"] != turn["us_score"] or end["them_score"] != turn["them_score"]
        )
        goal = ", gol" if scored else ""
        title = (
            f"tura {saved}, {who}, polowa {turn['half']} tura {turn['turn']}{goal}, "
            f"my {end['us_score']} : drefsante {end['them_score']}"
        )
        figure = draw_side_turn(
            game,
            end,
            turn["arrows"],
            turn["ball"],
            actor=turn["side"],
            title=title,
        )
        name = f"tura_{saved:02d}.png"
        save_comparison_png(folder / name, figure, dpi=120)
        lines.append(
            f"{folder.name}/{name} polowa {turn['half']} tura {turn['turn']} {who}{goal}"
        )
        print(f"TURA {folder.name} {saved} {who}", flush=True)

    def open_from(shot: dict, actor_id: str) -> dict:
        side = "us" if actor_id == our_team().team_id else "them"
        return {
            "actor_id": actor_id,
            "side": side,
            "half": shot["half"],
            "turn": shot["us_turn"] if side == "us" else shot["them_turn"],
            "arrows": [],
            "ball": [],
            "end": shot,
            "changed": False,
            "us_score": shot["us_score"],
            "them_score": shot["them_score"],
        }

    def one_step(action):
        nonlocal open_turn, skip_until_turn
        if skip_until_turn:
            if proc_name() != "Turn":
                return original(action)
            skip_until_turn = False
        team = game.state.current_team
        actor_id = None if team is None else team.team_id
        if (
            open_turn is not None
            and actor_id is not None
            and actor_id != open_turn["actor_id"]
        ):
            flush()
        before = _shot(game, our_team())
        done = original(action)
        after = _shot(game, our_team())
        if game.state.round < 1:
            return done
        wiped = len(before["players"]) >= 12 and len(after["players"]) <= 2
        if wiped:
            frozen = before
            frozen["us_score"] = after["us_score"]
            frozen["them_score"] = after["them_score"]
            if open_turn is None and actor_id is not None:
                open_turn = open_from(frozen, actor_id)
            if open_turn is not None:
                open_turn["end"] = frozen
                open_turn["changed"] = True
                flush()
            skip_until_turn = True
            return done
        score_changed = (
            before["us_score"] != after["us_score"] or before["them_score"] != after["them_score"]
        )
        if not _changed(before, after):
            if score_changed and open_turn is not None:
                open_turn["end"]["us_score"] = after["us_score"]
                open_turn["end"]["them_score"] = after["them_score"]
                open_turn["changed"] = True
            return done
        if open_turn is None:
            if actor_id is None:
                return done
            open_turn = open_from(before, actor_id)
        arrow = _ball_arrow(before, after)
        if arrow is not None:
            open_turn["ball"].append(arrow)
        open_turn["arrows"].extend(_arrows(before, after))
        open_turn["end"] = after
        open_turn["changed"] = True
        return done

    game._one_step = one_step
    game.init()
    flush()
    team = our_team()
    opp = game.get_opp_team(team)
    us_score = int(team.state.score)
    them_score = int(opp.state.score)
    print(f"KONIEC {folder.name} tur {saved} wynik {us_score}-{them_score}", flush=True)
    return saved, us_score, them_score


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", default="formation-jepa-tour")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--games", type=int, default=5)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    legend = OUT / "legenda.txt"
    if args.out != OUT and legend.is_file() and not (out / "legenda.txt").is_file():
        (out / "legenda.txt").write_text(legend.read_text(encoding="utf-8"), encoding="utf-8")
    lines: list[str] = []
    headers: list[str] = []
    counts: list[int] = []
    for i in range(1, args.games + 1):
        folder = out / f"gra{i}"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("tura_*.png"):
            old.unlink()
        n, a, b = _play(folder, we_home=(i % 2 == 1), lines=lines, bot_id=args.bot)
        headers.append(f"gra{i} tur {n} wynik {a}-{b}")
        counts.append(n)
    body: list[str] = []
    start = 0
    for header, n in zip(headers, counts):
        body.append(header)
        body.extend(lines[start : start + n])
        start += n
    (out / "index.txt").write_text("\n".join(body) + "\n", encoding="utf-8")
    print("KONIEC indeks", out / "index.txt", flush=True)
    return 0 if all(counts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
