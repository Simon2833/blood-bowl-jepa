"""Rollouty z gałęzi: kilka planów ról, kilka seedów kości, horyzont 2–3 tur rywala.

Wołane z mine_hard_positions.py na żywym meczu z forward modelem.
Sam skrypt puszcza jedną grę ze scripted, żeby dało się go uruchomić osobno.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mag_bb.agents.role_planner import assign_roles, classify_phase  # noqa: E402
from mag_bb.jepa.danger_head import proxy_observation  # noqa: E402

VARIANTS = (
    {
        "name": "full",
        "SAFETY": True,
        "MARK_THREATS": True,
        "OUTLETS": True,
        "SAFE_FIRST": True,
        "CARRIER_SAFE": True,
        "LOOSE_SECURE": True,
        "PRESS_LOOSE": True,
    },
    {
        "name": "no_safety",
        "SAFETY": False,
        "MARK_THREATS": True,
        "OUTLETS": True,
        "SAFE_FIRST": True,
        "CARRIER_SAFE": True,
        "LOOSE_SECURE": True,
        "PRESS_LOOSE": True,
    },
    {
        "name": "no_mark",
        "SAFETY": True,
        "MARK_THREATS": False,
        "OUTLETS": True,
        "SAFE_FIRST": True,
        "CARRIER_SAFE": True,
        "LOOSE_SECURE": True,
        "PRESS_LOOSE": True,
    },
    {
        "name": "dice_first",
        "SAFETY": True,
        "MARK_THREATS": True,
        "OUTLETS": True,
        "SAFE_FIRST": False,
        "CARRIER_SAFE": False,
        "LOOSE_SECURE": False,
        "PRESS_LOOSE": False,
    },
)


def _apply(bot, spec: dict) -> None:
    for key, value in spec.items():
        if key == "name":
            continue
        setattr(bot, key, value)
    bot.DANGER_HEAD = False
    bot._danger = None
    bot._roles = None
    bot._role_key = None


def _opp_progress(start_half: int, start_turn: int, game, opp) -> int:
    half = int(game.state.half)
    turn = int(opp.state.turn)
    if half <= start_half:
        return max(0, turn - start_turn)
    return max(0, (8 - start_turn) + turn + 8 * (half - start_half - 1))


def _play_horizon(game, our_team, *, horizon: int, step_cap: int) -> dict:
    opp = game.get_opp_team(our_team)
    start_them = int(opp.state.score)
    start_us = int(our_team.state.score)
    start_half = int(game.state.half)
    start_turn = int(opp.state.turn)
    carrier = game.get_ball_carrier()
    had_ball = carrier is not None and carrier.team == our_team
    downed0 = sum(1 for p in our_team.players if p.position is not None and not p.state.up)
    from mine_hard_positions import _StopAt

    agents = (game.home_agent, game.away_agent)
    saved = [(agent, agent.act, agent.human) for agent in agents]

    def _watch(current) -> bool:
        opp_now = current.get_opp_team(our_team)
        return _opp_progress(start_half, start_turn, current, opp_now) < horizon

    for agent, orig, _human in saved:
        agent.human = False

        def wrapped(current, fn=orig):
            if not _watch(current):
                raise _StopAt()
            from mine_hard_positions import _safe_call

            return _safe_call(current, fn)

        agent.act = wrapped
    steps = 0
    try:
        if not game.state.game_over and game.actor is not None:
            game.step(game.actor.act(game))
            steps = 1
    except _StopAt:
        steps = 1
    finally:
        for agent, fn, human in saved:
            agent.act = fn
            agent.human = human
    opp = game.get_opp_team(our_team)
    carrier = game.get_ball_carrier()
    have = carrier is not None and carrier.team == our_team
    them_td = int(opp.state.score) > start_them
    lost = had_ball and not have and int(our_team.state.score) == start_us
    downed = sum(1 for p in our_team.players if p.position is not None and not p.state.up) - downed0
    dist = 99
    if carrier is not None and carrier.team != our_team and carrier.position is not None:
        dist = abs(int(carrier.position.x) - int(game.get_opp_endzone_x(carrier.team)))
    return {
        "label": int(them_td or lost),
        "opp_td": int(them_td),
        "lost_ball": int(lost),
        "downed": int(downed),
        "dist": int(dist),
        "steps": steps,
    }


def _our_team(game, our_is_home: bool):
    return game.state.home_team if our_is_home else game.state.away_team


def rollout_position(
    game,
    step: int,
    *,
    our_is_home: bool,
    roles_bot,
    other_bot,
    env,
    seeds: list[int],
    horizon: int,
    match_id: int,
) -> tuple[list[dict], str | None]:
    """Z jednej pozycji: warianty × seedy. Po każdym wraca do `step`."""
    rows: list[dict] = []
    home, away = game.home_agent, game.away_agent
    try:
        for spec in VARIANTS:
            for seed in seeds:
                random.seed(seed)
                np.random.seed(seed)
                game.revert(step)
                our = _our_team(game, our_is_home)
                opp = game.get_opp_team(our)
                _apply(roles_bot, spec)
                roles_bot.new_game(game, our)
                other_bot.new_game(game, opp)
                if our_is_home:
                    game.home_agent = roles_bot
                    game.away_agent = other_bot
                else:
                    game.home_agent = other_bot
                    game.away_agent = roles_bot
                phase = classify_phase(game, our, None)
                roles = assign_roles(
                    game,
                    our,
                    phase,
                    safety=spec["SAFETY"],
                    mark=spec["MARK_THREATS"],
                    outlets=spec["OUTLETS"],
                    press=spec["PRESS_LOOSE"],
                    loose_screen=spec["LOOSE_SECURE"],
                )
                obs = proxy_observation(env, game, our, roles.to_assignment())
                outcome = _play_horizon(game, our, horizon=horizon, step_cap=400)
                if obs is None:
                    continue
                spatial, non_spatial = obs
                rows.append(
                    {
                        "match": match_id,
                        "variant": spec["name"],
                        "seed": seed,
                        "phase": phase,
                        "spatial": torch.from_numpy(np.array(spatial, copy=True)).float(),
                        "non_spatial": torch.from_numpy(np.array(non_spatial, copy=True)).float(),
                        **outcome,
                    }
                )
    except Exception as exc:
        return rows, f"{type(exc).__name__}: {exc}"
    finally:
        try:
            game.revert(step)
        except Exception:
            pass
        game.home_agent = home
        game.away_agent = away
    return rows, None


def main() -> int:
    """Jedna gra ze scripted. Pełne wydobycie: mine_hard_positions.py."""
    sys.argv = [
        sys.argv[0],
        "--opponent",
        "scripted",
        "--games",
        "1",
        "--seeds",
        "2",
        "--max-positions",
        "2",
        "--round",
        "demo",
    ]
    import mine_hard_positions as mine

    return mine.main()


if __name__ == "__main__":
    raise SystemExit(main())
