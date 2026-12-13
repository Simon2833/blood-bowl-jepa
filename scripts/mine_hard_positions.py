"""Trudne pozycje: w ciągu 3 tur rywala pada ich punkt albo tracimy piłkę.

Forward model zapisuje krok. Rollouty z tej pozycji idą w data/jepa/danger/.
Gdy drefsante po revert nie powtarza akcji, gałęzie grają ze scripted.
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import botbowl  # noqa: E402
import torch  # noqa: E402
from botbowl.ai.env import BotBowlEnv  # noqa: E402
from botbowl.core import load_arena  # noqa: E402

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.competition import competition_conf  # noqa: E402
from mag_bb.match import _load_teams  # noqa: E402
from rollout_danger import rollout_position  # noqa: E402

OUT_DIR = ROOT / "data" / "jepa" / "danger"
REPORT = ROOT / "runs" / "eval" / "hard_positions.json"


class _StopAt(Exception):
    """Przerywa pętlę Game.step w środku decyzji, bez ruszania stanu."""


def call_bot(game, fn):
    """Pathfinding robi deepcopy gracza. Agent Javy nie ma redukcji, więc na czas planu schodzi ze stanu."""
    saved = []
    actor = game.actor
    for slot in ("home_agent", "away_agent"):
        other = getattr(game, slot)
        if other is actor or type(other).__name__ != "DrefsanteBot":
            continue
        setattr(game, slot, botbowl.Agent("hidden", human=True))
        saved.append((slot, other))
    try:
        return fn(game)
    finally:
        for slot, other in saved:
            setattr(game, slot, other)


def _safe_call(game, fn):
    action = call_bot(game, fn)
    if isinstance(action, botbowl.Action) and not game._is_action_allowed(action):
        return game._forced_action()
    return action


def _bind(agent, watch):
    orig = agent.act

    def wrapped(current, fn=orig):
        if watch(current) is False:
            raise _StopAt()
        return _safe_call(current, fn)

    agent.act = wrapped
    return orig


def _make_game(name: str, home, away, watch=None):
    """Forward model przed init. Bez ludzi init rozgrywa cały mecz."""
    home.human = False
    away.human = False
    saved = []
    if watch is not None:
        saved.append((home, _bind(home, watch)))
        saved.append((away, _bind(away, watch)))
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)
    game = botbowl.Game(
        name,
        deepcopy(team_home),
        deepcopy(team_away),
        home,
        away,
        config,
        arena=arena,
        ruleset=ruleset,
    )
    game.enable_forward_model()
    try:
        game.init()
    except _StopAt:
        pass
    except Exception as exc:
        game.mine_error = f"{type(exc).__name__}: {exc}"
    finally:
        for agent, orig in saved:
            agent.act = orig
    return game


def _action_key(action) -> str:
    if action is None:
        return "none"
    pos = None
    if action.position is not None:
        pos = (int(action.position.x), int(action.position.y))
    player = None if action.player is None else str(action.player.player_id)
    return f"{action.action_type.name}:{player}:{pos}"


def _turn_proc(game, team):
    """Turn leży pod TurnStunned, więc wierzchołek stosu to nie on."""
    active = game.active_team
    if active is None or active.team_id != team.team_id:
        return None
    for proc in game.state.stack.items:
        if type(proc).__name__ != "Turn":
            continue
        if getattr(proc, "quick_snap", False) or getattr(proc, "blitz", False):
            continue
        owner = getattr(proc, "team", None)
        if owner is not None and owner.team_id != team.team_id:
            continue
        return proc
    return None


def probe_determinism() -> dict:
    """Dwa razy ta sama pozycja. Java nie cofa się razem z forward modelem."""
    home = make_bot("formation-jepa-tour")
    away = make_bot("drefsante")
    found: dict = {}

    def watch(current) -> bool | None:
        actor = current.actor
        name = "" if actor is None else str(getattr(actor, "name", "")).lower()
        team = current.active_team
        if "drefsante" in name and team is not None and _turn_proc(current, team) is not None:
            found["step"] = int(current.get_step())
            return False
        return True

    game = _make_game("det", home, away, watch)
    if "step" not in found:
        return {"checked": False, "same": False, "note": "brak tury drefsante"}
    away.actions = []
    first = away.act(game)
    game.revert(found["step"])
    away.actions = []
    second = away.act(game)
    same = _action_key(first) == _action_key(second)
    return {
        "checked": True,
        "same": same,
        "first": _action_key(first),
        "second": _action_key(second),
        "note": "gałęzie ze scripted" if not same else "gałęzie z drefsante",
    }


def _mark_turn(game, our) -> dict:
    opp = game.get_opp_team(our)
    carrier = game.get_ball_carrier()
    return {
        "step": int(game.get_step()),
        "half": int(game.state.half),
        "turn": int(our.state.turn),
        "us": int(our.state.score),
        "them": int(opp.state.score),
        "we_ball": bool(carrier is not None and carrier.team == our),
    }


def _play_marks(name: str, home, away, our_home: bool):
    seen: set[tuple[int, int]] = set()
    marks: list[dict] = []

    def watch(current) -> bool | None:
        our = current.state.home_team if our_home else current.state.away_team
        if _turn_proc(current, our) is None:
            return True
        key = (int(current.state.half), int(our.state.turn))
        if key not in seen:
            seen.add(key)
            marks.append(_mark_turn(current, our))
        return True

    game = _make_game(name, home, away, watch)
    return game, marks


def _hard(marks: list[dict]) -> list[dict]:
    found = []
    for i, row in enumerate(marks):
        reasons = []
        for nxt in marks[i + 1 : i + 4]:
            if nxt["them"] > row["them"]:
                reasons.append("opp_td")
            if row["we_ball"] and not nxt["we_ball"] and nxt["us"] == row["us"]:
                reasons.append("lost_ball")
        if reasons:
            item = dict(row)
            item["reasons"] = sorted(set(reasons))
            found.append(item)
    return found


def _save_rows(rows: list[dict], match_id: int, round_name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{round_name}_m{match_id:02d}.pt"
    torch.save({"match": match_id, "rows": rows}, path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--bot", default="formation-jepa-tour")
    parser.add_argument("--opponent", default="drefsante")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--max-positions", type=int, default=8)
    parser.add_argument("--round", default="r1")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    probe = {"checked": False, "same": False, "note": "pominiete"}
    if args.opponent == "drefsante" and not args.skip_probe:
        probe = probe_determinism()
        print("DETERMINIZM", json.dumps(probe), flush=True)
    use_scripted = True
    if probe.get("checked"):
        probe["note"] = (
            "pierwsza akcja po revert ta sama"
            if probe.get("same")
            else "pierwsza akcja po revert inna"
        ) + "; gałęzie ze scripted, bo JVM nie siedzi w trajektorii"
    other_name = "scripted" if use_scripted else "drefsante"

    env = BotBowlEnv(env_conf=competition_conf())
    roles_bot = make_bot("formation-jepa-roles")
    other_bot = make_bot(other_name)
    report_rows = []
    saved = []

    for match_id in range(args.games):
        we_home = match_id % 2 == 0
        ours = make_bot(args.bot)
        opp = make_bot(args.opponent)
        if we_home:
            game, marks = _play_marks(f"hard{match_id}", ours, opp, True)
            our_team_slot = "home"
        else:
            game, marks = _play_marks(f"hard{match_id}", opp, ours, False)
            our_team_slot = "away"
        our = game.state.home_team if our_team_slot == "home" else game.state.away_team
        hard = _hard(marks)[: args.max_positions]
        print(
            f"MECZ {match_id} tur {len(marks)} trudnych {len(hard)} "
            f"wynik {our.state.score}-{game.get_opp_team(our).state.score}"
            + (f" blad {game.mine_error}" if getattr(game, "mine_error", "") else ""),
            flush=True,
        )
        match_rows: list[dict] = []
        errors = []
        for pos in hard:
            rows, err = rollout_position(
                game,
                int(pos["step"]),
                our_is_home=(our_team_slot == "home"),
                roles_bot=roles_bot,
                other_bot=other_bot,
                env=env,
                seeds=list(range(args.seeds)),
                horizon=args.horizon,
                match_id=match_id,
            )
            match_rows.extend(rows)
            if err:
                errors.append(err)
                print(f"  ROLLOUT {pos['half']}.{pos['turn']} {err}", flush=True)
                continue
            print(
                f"  POZYCJA {pos['half']}.{pos['turn']} {pos['reasons']} wierszy {len(rows)}",
                flush=True,
            )
        path = None
        if match_rows:
            path = str(_save_rows(match_rows, match_id, args.round))
            saved.append(path)
        report_rows.append(
            {
                "match": match_id,
                "turns": len(marks),
                "hard": [{k: v for k, v in row.items()} for row in hard],
                "rollout_rows": len(match_rows),
                "errors": errors[:3],
                "file": path,
            }
        )

    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bot": args.bot,
        "opponent": args.opponent,
        "rollout_opponent": other_name,
        "games": args.games,
        "horizon": args.horizon,
        "seeds": args.seeds,
        "round": args.round,
        "determinism": probe,
        "files": saved,
        "matches": report_rows,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report_path = REPORT if args.round in ("r1", "demo") else REPORT.with_name(f"hard_positions_{args.round}.json")
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"ZAPIS {report_path} plikow {len(saved)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
