"""Krok meczu: akcja, posiadanie, źródło planu. Nie zmienia decyzji pinu."""
from __future__ import annotations

from typing import Any

import botbowl.core.pathfinding as pf
from botbowl.core.table import OutcomeType

_CAUSE_PRIORITY = (
    (OutcomeType.PUSHED_INTO_CROWD, "tlum"),
    (OutcomeType.FAILED_DODGE, "unik"),
    (OutcomeType.FAILED_GFI, "gfi"),
    (OutcomeType.FAILED_PICKUP, "odbior"),
    (OutcomeType.FUMBLE, "podanie"),
    (OutcomeType.INACCURATE_PASS, "podanie"),
    (OutcomeType.FAILED_CATCH, "podanie"),
    (OutcomeType.INTERCEPTION, "podanie"),
    (OutcomeType.KNOCKED_DOWN, "blok"),
    (OutcomeType.BALL_BOUNCED, "odbicie"),
    (OutcomeType.BALL_SCATTER, "odbicie"),
)


def role_name(player) -> str:
    role = getattr(player, "role", None)
    name = getattr(role, "name", None)
    if name:
        return str(name)[:12]
    return "?"


def possession(game, our_team) -> tuple[str, str | None]:
    carrier = game.get_ball_carrier()
    if carrier is None:
        return "loose", None
    side = "us" if carrier.team == our_team else "them"
    return side, str(carrier.player_id)


def shot(game, our_team) -> dict[str, Any]:
    opp = game.get_opp_team(our_team)
    poss, carrier_id = possession(game, our_team)
    rows = []
    for team in (game.state.home_team, game.state.away_team):
        side = "us" if team.team_id == our_team.team_id else "them"
        for player in team.players:
            if player.position is None:
                continue
            rows.append(
                {
                    "id": str(player.player_id),
                    "role": role_name(player)[:3],
                    "x": int(player.position.x),
                    "y": int(player.position.y),
                    "side": side,
                    "up": bool(player.state.up),
                    "has_ball": str(player.player_id) == carrier_id,
                }
            )
    ball = game.get_ball_position()
    return {
        "players": rows,
        "ball": None if ball is None else (int(ball.x), int(ball.y)),
        "poss": poss,
        "carrier_id": carrier_id,
        "half": int(game.state.half),
        "us_turn": int(our_team.state.turn),
        "them_turn": int(opp.state.turn),
        "us_score": int(our_team.state.score),
        "them_score": int(opp.state.score),
    }


def changed(before: dict, after: dict) -> bool:
    if before["ball"] != after["ball"] or before["poss"] != after["poss"]:
        return True
    prev = {row["id"]: (row["x"], row["y"], row["up"]) for row in before["players"]}
    now = {row["id"]: (row["x"], row["y"], row["up"]) for row in after["players"]}
    return prev != now


def cause_from_reports(reports) -> str | None:
    seen = {rep.outcome_type for rep in reports}
    for kind, name in _CAUSE_PRIORITY:
        if kind in seen:
            return name
    return None


def _squares(path) -> int:
    if path is None or path.steps is None:
        return 0
    return max(0, len(path.steps) - 1)


def _segment(game, player, positions, action_name: str, ball_carrier, *, formation: bool, slot) -> dict:
    dest = positions[-1] if positions else None
    path = None
    if player is not None and dest is not None and action_name in ("START_MOVE", "START_BLITZ", "START_FOUL", "START_HANDOFF"):
        try:
            path = pf.get_safest_path(game, player, dest)
        except Exception:
            path = None
    squares = _squares(path) if path is not None else len(positions)
    moves_left = int(player.num_moves_left()) if player is not None else 0
    gfi = max(0, squares - moves_left) if player is not None else 0
    slot_left = None
    if slot is not None and dest is not None:
        slot_left = abs(int(dest.x) - int(slot.x)) + abs(int(dest.y) - int(slot.y))
    elif slot is not None and player is not None and player.position is not None:
        slot_left = abs(int(player.position.x) - int(slot.x)) + abs(int(player.position.y) - int(slot.y))
    return {
        "player_id": None if player is None else str(player.player_id),
        "role": None if player is None else role_name(player),
        "action": action_name,
        "path_len": int(squares),
        "path_prob": None if path is None else round(float(path.prob), 4),
        "gfi": int(gfi),
        "is_carrier": player is not None and player is ball_carrier,
        "slot_left": None if slot_left is None else int(slot_left),
        "formation": formation,
    }


def plan_snapshot(bot, game, ball_carrier) -> dict:
    actions = list(getattr(bot, "actions", []) or [])
    formed = bool(getattr(bot, "_trace_form_now", False))
    targets = getattr(bot, "_formation_targets", {}) or {}
    segments = []
    i = 0
    while i < len(actions):
        action = actions[i]
        name = action.action_type.name
        if not (name.startswith("START_") or name in ("END_TURN", "STAND_UP", "BLOCK", "PASS", "HANDOFF", "FOUL")):
            i += 1
            continue
        positions = []
        j = i + 1
        while j < len(actions) and not actions[j].action_type.name.startswith("START_"):
            if actions[j].position is not None:
                positions.append(actions[j].position)
            if actions[j].action_type.name in ("END_TURN",):
                break
            j += 1
        player = action.player
        slot = targets.get(player) if formed else None
        segments.append(
            _segment(
                game,
                player,
                positions,
                name,
                ball_carrier,
                formation=formed and player is not None and player in targets,
                slot=slot,
            )
        )
        i = max(j, i + 1)
    source = "formation" if formed else "scripted"
    return {"source": source, "segments": segments}


def attach_plan_trace(bot) -> None:
    if getattr(bot, "_trace_attached", False):
        return
    orig_plan = bot._make_plan
    orig_form = bot._formation_step

    def formation_step(game):
        bot._trace_form_now = False
        ok = orig_form(game)
        bot._trace_form_now = bool(ok)
        return ok

    def make_plan(game, ball_carrier):
        bot._trace_form_now = False
        orig_plan(game, ball_carrier)
        bot._trace_plan = plan_snapshot(bot, game, ball_carrier)

    bot._formation_step = formation_step
    bot._make_plan = make_plan
    bot._trace_attached = True
    bot._trace_plan = None
    bot._trace_form_now = False


def _segment_for(plan: dict | None, action) -> dict:
    if not plan or action is None:
        return {}
    pid = None if action.player is None else str(action.player.player_id)
    for seg in plan["segments"]:
        if seg["player_id"] is not None and seg["player_id"] == pid:
            return seg
    if plan["source"] == "formation" and plan["segments"]:
        return plan["segments"][0]
    return {}


def step_record(
    game, our_team, bot, action, before: dict, after: dict, reports, *, actor_team, carrier_tz, meta_action=None
) -> dict:
    ours = actor_team is not None and actor_team.team_id == our_team.team_id
    plan = getattr(bot, "_trace_plan", None) if ours else None
    meta = meta_action if meta_action is not None else action
    seg = _segment_for(plan, meta) if ours else {}
    if not ours:
        source = "drefsante"
    elif seg.get("formation") or (plan and plan.get("source") == "formation" and seg):
        source = "formation"
    elif plan and plan.get("source") == "escape":
        source = "escape"
    elif plan:
        source = "scripted"
    else:
        source = "silnik"
    named = action if action is not None else meta
    if named is None:
        action_name = "NONE"
        role = None
    else:
        action_name = named.action_type.name
        role_player = named.player if named.player is not None else (None if meta is None else meta.player)
        role = None if role_player is None else role_name(role_player)
    return {
        "half": after["half"],
        "us_turn": after["us_turn"],
        "them_turn": after["them_turn"],
        "us_score": after["us_score"],
        "them_score": after["them_score"],
        "action": action_name,
        "role": role,
        "actor": "us" if ours else "them",
        "source": source,
        "path_len": seg.get("path_len"),
        "path_prob": seg.get("path_prob"),
        "gfi": seg.get("gfi"),
        "is_carrier": bool(seg.get("is_carrier")),
        "slot_left": seg.get("slot_left"),
        "carrier_tz": carrier_tz,
        "poss_before": before["poss"],
        "poss_after": after["poss"],
        "carrier_before": before["carrier_id"],
        "carrier_after": after["carrier_id"],
        "cause": cause_from_reports(reports),
        "scored": any(rep.outcome_type == OutcomeType.TOUCHDOWN for rep in reports),
    }


def losses_from(steps: list[dict]) -> list[dict]:
    """Utrata: nasza piłka schodzi i nie wraca przed następną naszą turą. Punkt nie jest utratą."""
    found = []
    pending = None
    for index, row in enumerate(steps):
        if pending is not None:
            if row["us_score"] > pending["us_score"] or row.get("scored") or row["poss_after"] == "us":
                pending = None
            elif row["us_turn"] > pending["us_turn"] and row["actor"] == "us":
                found.append(pending)
                pending = None
        if row.get("scored"):
            continue
        if row["poss_before"] == "us" and row["poss_after"] != "us":
            pending = _loss_row(steps, index, row)
    if pending is not None:
        found.append(pending)
    return found


def _loss_row(steps: list[dict], index: int, row: dict) -> dict:
    pending = {
        "game": row.get("game"),
        "step": row.get("step"),
        "half": row["half"],
        "us_turn": row["us_turn"],
        "us_score": row["us_score"],
        "them_score": row["them_score"],
        "poss_after": row["poss_after"],
        "cause": row["cause"] or "inna",
        "source": row["source"],
        "action": row["action"],
        "role": row["role"],
        "is_carrier": row["is_carrier"],
        "path_len": row["path_len"],
        "path_prob": row["path_prob"],
        "gfi": row["gfi"],
        "slot_left": row["slot_left"],
        "actor": row["actor"],
    }
    if pending["cause"] in ("inna", "odbicie") and pending["action"] in ("BLOCK", "START_BLOCK", "START_BLITZ"):
        pending["cause"] = "blok"
    if pending["cause"] != "inna" and pending["action"] != "NONE" and pending["path_len"] is not None:
        return pending
    for prev in reversed(steps[max(0, index - 8) : index]):
        if pending["cause"] == "inna" and prev.get("cause"):
            pending["cause"] = prev["cause"]
        if pending["action"] == "NONE" and prev["action"] != "NONE":
            pending["source"] = prev["source"]
            pending["action"] = prev["action"]
            pending["role"] = prev["role"]
            pending["actor"] = prev["actor"]
        if pending["path_len"] is None and prev.get("path_len") is not None and prev["actor"] == pending["actor"]:
            pending["is_carrier"] = prev["is_carrier"]
            pending["path_len"] = prev["path_len"]
            pending["path_prob"] = prev["path_prob"]
            pending["gfi"] = prev["gfi"]
            pending["slot_left"] = prev["slot_left"]
            pending["source"] = prev["source"]
    if pending["cause"] in ("inna", "odbicie") and pending["action"] in ("BLOCK", "START_BLOCK", "START_BLITZ"):
        pending["cause"] = "blok"
    return pending


def hook_game(game, bot, on_step, *, we_home: bool) -> None:
    original = game._one_step

    def our_team():
        return game.state.home_team if we_home else game.state.away_team

    last = {"meta": None, "team": None}

    def one_step(action):
        if action is not None and action.player is not None:
            last["meta"] = action
            last["team"] = game.state.current_team
        team = our_team()
        before = shot(game, team)
        actor_team = game.state.current_team if action is not None else last["team"]
        carrier = game.get_ball_carrier()
        carrier_tz = None if carrier is None else int(game.num_tackle_zones_in(carrier))
        n_reports = len(game.state.reports)
        done = original(action)
        team = our_team()
        after = shot(game, team)
        after_reports = game.state.reports[n_reports:]
        if game.state.round >= 1 and changed(before, after):
            row = step_record(
                game,
                team,
                bot,
                action,
                before,
                after,
                after_reports,
                actor_team=actor_team,
                carrier_tz=carrier_tz,
                meta_action=last["meta"],
            )
            on_step(row, before, after)
        return done

    game._one_step = one_step
